"""Server-side HTML rendering for the public archive pages.

Small, pure functions (no DB / ORM lazy loads) that build the archive index and
single-issue views inside a shared site shell. Kept separate from the route
handlers so the markup is unit-testable. Styling lives in
``server/static/issue.css`` (the edition markup ``render_issue_body`` emits,
shared with the landing page) and ``server/static/app.css`` (page chrome),
both linked by ``page_shell``; the look mirrors the landing page
(``server/static/index.html``).

Callers pass already-loaded data: ``Issue`` rows (scalar attributes only) and a
pre-fetched ``items`` list for the issue view — so nothing here triggers an
async lazy load.
"""

from __future__ import annotations

import hashlib
import html
import re
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from urllib.parse import quote, urlencode

from server import STATIC_DIR

from ai_news import archive_search, config, funding, funding_filter, raw_feed
from ai_news.audio import feed as podcast_feed
from ai_news.digest import (
    AI_CAVEAT,
    OPEN_SOURCE_LEAD,
    OPEN_SOURCE_LINK_TEXT,
    OPEN_SOURCE_URL,
    CHECKIN_HEADING_PREFIX,
    CHECKIN_QUIET_HEADING,
    CHECKIN_SIGNIFICANT_HEADING,
    FUNDING_CLOSING_LABEL,
    FUNDING_HEADING,
    FUNDING_ROLLING,
    _checkin_edition_date,
    _checkin_heading,
    _checkin_label,
    _checkin_links,
    _checkin_story_title,
    _checkin_trailing_links,
    _fmt_source,
    _funding_who,
    _icymi_item,
    _icymi_published,
    _issue_checkins,
    _issue_funding,
    _issue_icymi,
    _issue_quick_takes,
    _issue_releases,
    _lighter_side_item,
    _release_figures,
    _quick_take_attribution,
    _split_checkin_items,
    blurb_html,
    checkin_update_html,
    correction_label,
    funding_deadline,
    funding_tail,
    issue_corrections,
    quote_html,
    card_image_text,
    IMAGE_TEXT_LABEL,
    release_cost_text,
    split_funding,
    vibes_html_paragraphs,
)
from ai_news.funding_filter import Filters

__all__ = [
    "page_shell",
    "not_found_page",
    "render_not_found",
    "render_archive_index",
    "render_archive_issue",
    "render_issue_body",
    "render_podcast_page",
    "render_raw_page",
    "render_releases_page",
    "render_sources_page",
    "subscribe_pitch",
    "group_issues_by_month",
]


def _esc(s: str | None) -> str:
    return html.escape(s or "")


def _safe_url(url: str | None) -> str:
    """Only let http(s) links through; neutralise ``javascript:`` / ``data:`` etc.

    Defence in depth: pipeline items carry real sourced URLs, but the human-
    review loop can incorporate maintainer-suggested items, so we validate the
    scheme at render time too (``_esc`` blocks quote-breakouts but not a
    ``javascript:`` href). Non-http(s) collapses to a dead ``#``.
    """
    u = url.strip() if isinstance(url, str) else ""
    return u if u.lower().startswith(("http://", "https://")) else "#"


# Site-wide rule: a link that LEAVES the site opens in a new tab. A reader who
# clicks a story out of the landing page shouldn't lose the page, signup form
# included; the archive matches so the two edition surfaces read the same; and
# /sources' outbound links have always advertised it with the ``↗`` glyph
# ``.src-name::after`` appends. ``rel`` blocks the opened page's
# ``window.opener`` access + referrer leak. Links WITHIN the publication — the
# nav, the pager, a check-in's edition heading, /#contact — stay in-tab.
# (``admin.html`` already does this for the item links it renders.)
_NEW_TAB = ' target="_blank" rel="noopener noreferrer"'


def _ext(url: str) -> str:
    """New-tab attributes for an outbound link, keyed off the *validated* URL.

    Empty for a dead ``#`` — the scheme allowlist neutralised that href, and
    opening a blank tab on it would be worse than the inert link we render.
    """
    return "" if not url or url == "#" else _NEW_TAB


def _truncate(s: str, limit: int) -> str:
    """Truncate a *raw* (un-escaped) string to ``limit`` chars + ellipsis.

    Always truncate before escaping — slicing an already-escaped string can cut
    a multi-char entity (``&amp;`` → ``&am``) and emit broken HTML.
    """
    return s[: limit - 1].rstrip() + "…" if len(s) > limit else s


def _fmt_date(d: date) -> str:
    # e.g. "1 Jun 2026" — compact and locale-neutral.
    return f"{d.day} {d.strftime('%b %Y')}"


def _month_label(d: date) -> str:
    return d.strftime("%B %Y")


# The email subject's house prefix ("Digest: <top story>, <second story>",
# llm/provider.py). It tells an inbox which sender this is; on our own pages,
# in a search result or a feed it spends the first eight characters, the ones
# that survive truncation, on a word that says nothing. Matched the way
# provider._ensure_digest_prefix accepts it: any case, any spacing.
_SUBJECT_PREFIX_RE = re.compile(r"(?i)^digest\s*:\s*")


def headline(subject: str | None) -> str:
    """An edition's subject without the email's house prefix ("" when there is
    no subject). The one place the web, the feed and the page title strip it."""
    return _SUBJECT_PREFIX_RE.sub("", (subject or "").strip()).strip()


# --- Page shell -------------------------------------------------------------


# The woff2 faces that paint above the fold on every page (nameplate, dateline,
# headings, body), preloaded ahead of the stylesheets so the first paint is in
# the web fonts rather than the fallback serif whenever the network allows.
# index.html carries the same links (a test keeps the two in sync); fonts.css
# declares the metric-matched *Fallback faces that stop a late swap re-wrapping.
FONT_PRELOADS = (
    "newsreader-normal-400-700-latin.woff2",
    "fraunces-normal-400-700-latin.woff2",
    "fraunces-italic-400-700-latin.woff2",
    "ibm-plex-mono-normal-400-latin.woff2",
    "ibm-plex-mono-normal-600-latin.woff2",
)


def _content_version(name: str) -> str:
    """The ``?v=`` suffix fonts.css carries on this file's URL (first 8 hex chars
    of its SHA-1 — scripts/selfhost_fonts.py writes the same), so a preload hits
    the same cache entry as the @font-face, and a regenerated file is a new URL
    rather than a month-old cached one. "" when the file can't be read: this
    runs at import, so a missing font must cost one preload's cache hit, never
    the web service's boot (#610 review); the static-assets test still pins
    every listed file against fonts.css in CI."""
    try:
        return hashlib.sha1(Path(STATIC_DIR, "fonts", name).read_bytes()).hexdigest()[:8]
    except OSError:
        return ""


def _preload_link(name: str) -> str:
    version = _content_version(name)
    href = f"/static/fonts/{name}" + (f"?v={version}" if version else "")
    return f'<link rel="preload" href="{href}" as="font" type="font/woff2" crossorigin>'


FONT_PRELOAD_HTML = "\n".join(_preload_link(name) for name in FONT_PRELOADS)


# The Atom feed of sent editions (archive_routes.feed). Every page head carries
# the autodiscovery link, so a reader given any page's URL finds the feed;
# index.html carries the same line (a test keeps the two in sync).
FEED_PATH = "/feed.xml"
FEED_LINK_HTML = (
    f'<link rel="alternate" type="application/atom+xml" '
    f'title="Integuide AI News" href="{FEED_PATH}">'
)


# The audio edition's podcast feed, and the page that says how to listen to it
# (server/audio_routes.py). Heads link the feed, for apps; the footer links the
# page, for people. Only once the maintainer has made the audio edition public
# (config.AUDIO_PUBLIC); until then nothing points at either.
PODCAST_PATH = podcast_feed.FEED_PATH
LISTEN_PATH = podcast_feed.LISTEN_PATH
# Directories the show is listed in, in order: ("Apple Podcasts", "https://…").
# Their buttons come first on the page. Add one when the listing is live.
PODCAST_LISTINGS: tuple[tuple[str, str], ...] = ()


def _podcast_head_link() -> str:
    if not config.AUDIO_PUBLIC:
        return ""
    return (
        f'<link rel="alternate" type="application/rss+xml" '
        f'title="Integuide AI News (podcast)" href="{PODCAST_PATH}">'
    )


def _podcast_footer_link() -> str:
    return f' · <a href="{LISTEN_PATH}">Podcast</a>' if config.AUDIO_PUBLIC else ""


def top_nav(active: str = "", *, home: bool = False) -> str:
    """The links of the bar under the nameplate, the same on every page
    (the maintainer's list, 2026-12-23). ``active`` is the key of the page's
    own link. The home page needs no link to itself, and its Subscribe goes
    to the box further down it. ``.dateline`` in issue.css lays them out."""
    links = [("home", "/", "Home"), ("sources", "/sources", "Sources"), ("archive", "/archive", "Archive"),
             ("podcast", LISTEN_PATH, "Podcast"), ("code", OPEN_SOURCE_URL, "Code"),
             ("releases", RELEASES_PATH, "AI Releases"), ("funding", FUNDING_PATH, "Funding & Fellowships"),
             ("subscribe", "#subscribe" if home else SUBSCRIBE_HREF, "Subscribe")]
    skip = {"home"} if home else set()
    if not config.AUDIO_PUBLIC:
        skip.add("podcast")
    return '\n      <span class="dot">◆</span>\n      '.join(
        f'<a href="{_esc(href)}"' + (_NEW_TAB if key == "code" else "")
        + (' class="active"' if key == active else "") + f'>{_esc(label)}</a>'
        for key, href, label in links if key not in skip)


# index.html is a static file: the bar's links go in at the first marker, and
# its own footer's podcast link at the second, once the audio edition is public.
HOME_NAV_SLOT = "<!-- top nav -->"
HOME_PODCAST_SLOT = "<!-- podcast link -->"


def fill_home_links(page: str) -> str:
    """index.html with its top bar, and its footer's podcast link (or without, until public)."""
    link = (f' <span class="dot">·</span> <a href="{LISTEN_PATH}">Podcast</a>'
            if config.AUDIO_PUBLIC else "")
    return page.replace(HOME_NAV_SLOT, top_nav(home=True)).replace(HOME_PODCAST_SLOT, link)


def audio_player(audio) -> str:
    """The edition's episode as a player: the browser's own control, nothing
    fetched until it is pressed, and under it the way to follow the podcast.
    ``audio`` is ``{"url", "minutes"}`` or None (no episode, or the audio
    edition is not public yet). Page chrome like the subscribe pitch: never
    part of ``render_issue_body``."""
    if not audio:
        return ""
    minutes = audio.get("minutes")
    length = f" · {minutes} min" if minutes else ""
    return (
        '<div class="listen">'
        f'<p class="meta">Listen to this edition{length}</p>'
        f'<audio controls preload="none" src="{_esc(audio["url"])}"></audio>'
        f'<p class="meta listen-follow"><a href="{LISTEN_PATH}">Follow in a podcast app</a></p>'
        "</div>"
    )


# Hides an app button the visitor's device can't open, and copies the feed's
# address. Overcast's link opens only its iPhone and iPad app (on 2026-11-23
# the maintainer pressed it on an Android phone and nothing happened), so it
# shows only on iOS, an iPad that calls itself a Mac included; AntennaPod's is
# a web page that hands over to the Android app, so it hides only on iOS.
# Without the script every button shows. The copy button stays hidden until
# the script can do it.
_COPY_SCRIPT = """<script>
(() => {
  const ua = navigator.userAgent;
  const ios = /iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1);
  document.querySelectorAll("[data-platform]").forEach(a => {
    a.hidden = (a.dataset.platform === "ios") !== ios;
  });
  const button = document.querySelector("[data-copy]");
  if (!button || !navigator.clipboard) return;
  button.hidden = false;
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(button.dataset.copy);
      button.textContent = "Copied";
    } catch { button.textContent = "Select the address to copy it"; }
    setTimeout(() => { button.textContent = "Copy"; }, 2000);
  });
})();
</script>"""


def render_podcast_page(*, about: str, feed_url: str, episode: dict | None) -> str:
    """Body HTML for ``GET /podcast``: what the audio edition is, its newest
    episode, and the ways to follow it. ``episode`` is ``{"url", "minutes",
    "title", "date", "href"}`` or None before the first one.

    Each app button is the app's own documented link for a feed that is in no
    directory, read with curl: overcast.fm/podcasterinfo (iOS only, with
    Overcast installed; 2026-11-22), support.pocketcasts.com "Third Party
    Integration" (its web player, any device; 2026-11-22) and antennapod.org
    "Create an 'Open in AntennaPod' link" (Android; a page with instructions
    when the app isn't installed; 2026-11-23). Podcast Addict, Castro, Castbox
    and the rest document no such link (2026-11-23): the address and "Most
    other apps take it too" cover them. Apple documents no link that takes a
    feed, so its steps are written out, in Apple's words
    (podcasters.apple.com/support/3993)."""
    encoded = quote(feed_url, safe="")
    antennapod = "https://antennapod.org/deeplink/subscribe?" + urlencode(
        {"url": feed_url, "title": podcast_feed.SHOW_TITLE})
    listings = "".join(
        f'<a class="btn-link" href="{_esc(_safe_url(url))}"{_ext(_safe_url(url))}>{_esc(name)}</a>'
        for name, url in PODCAST_LISTINGS
    )
    latest = ""
    if episode:
        length = f" · {episode['minutes']} min" if episode.get("minutes") else ""
        latest = (
            "<h2>Latest episode</h2>"
            f'<p><a href="{_esc(episode["href"])}">{_esc(episode["title"])}</a></p>'
            '<div class="listen">'
            f'<p class="meta">{_fmt_date(episode["date"])}{length}</p>'
            f'<audio controls preload="none" src="{_esc(episode["url"])}"></audio>'
            "</div>"
        )
    return (
        '<article class="card legal">'
        "<h1>Listen to Integuide AI News</h1>"
        f"<p>{_esc(about)}</p>"
        f"{latest}"
        "<h2>Follow it in a podcast app</h2>"
        f'<p class="apps">{listings}'
        f'<a class="btn-link" data-platform="ios" href="overcast://x-callback-url/add?url={_esc(encoded)}">Overcast</a>'
        f'<a class="btn-link" href="https://pocketcasts.com/follow/{_esc(encoded)}"{_NEW_TAB}>Pocket Casts</a>'
        f'<a class="btn-link" data-platform="android" href="{_esc(antennapod)}"{_NEW_TAB}>AntennaPod</a>'
        "</p>"
        '<p class="muted">Overcast opens on an iPhone or iPad that has the app. '
        "Pocket Casts opens in the browser. "
        "AntennaPod opens on an Android phone that has the app.</p>"
        "<p><strong>Apple Podcasts:</strong> open <strong>Library</strong>, tap the "
        "<strong>…</strong> button, tap <strong>Add a Show by URL</strong>, and paste this "
        "address. Most other apps take it too.</p>"
        '<p class="feed-address">'
        f"<code>{_esc(feed_url)}</code>"
        f'<button type="button" class="btn-link" data-copy="{_esc(feed_url)}" hidden>Copy</button>'
        "</p>"
        "</article>"
        f"{_COPY_SCRIPT}"
    )


# The site icon three ways (scripts/render_icons.py makes the rasters): the SVG,
# a 192px PNG for clients that won't take an SVG, and the apple-touch-icon iOS
# and link unfurlers look for. Favicon services (Google's, which most apps use to
# show a site's icon) draw one no bigger than its file declares, so every one of
# these is square and large. index.html carries the same lines (a test keeps the
# two in sync).
ICON_LINK_HTML = (
    '<link rel="icon" href="/static/favicon.svg" type="image/svg+xml">\n'
    '<link rel="icon" href="/static/icon-192.png" type="image/png" sizes="192x192">\n'
    '<link rel="apple-touch-icon" href="/apple-touch-icon.png">'
)


# Where "Subscribe" goes from every page but the home page: the signup form's
# block on the home page (index.html gives it this id). A link rather than a
# second form on purpose: the form's anti-spam token and its typo-confirm
# state machine live in index.html's script, and one implementation is enough.
SUBSCRIBE_HREF = "/#subscribe"

# The release timeline (archive_routes.releases): every visible edition's
# "Notable AI releases" register as one dated list.
RELEASES_PATH = "/releases"

# The funding list (archive_routes.grants): every opportunity an edition has
# listed, open ones by closing date, closed ones underneath (docs/funding.md).
FUNDING_PATH = "/grants"

# integuide.com's Thanks page (website/app/thanks/): every page's footer links it,
# and so does static/index.html's, by the same URL.
THANKS_URL = "https://integuide.com/thanks"

# The last line of both site footers: the maintainer's sentence pointing at the
# public copy of the code (digest.OPEN_SOURCE_LEAD says where he gave it; the
# email's footer carries it too). static/index.html holds the same line by
# hand, and tests/test_public_site_polish.py keeps the two equal. The link
# doesn't wrap, so on a phone it moves whole to the next line rather than
# leaving "on GitHub." on a line of its own.
OPEN_SOURCE_FOOTER_HTML = (
    f'{_esc(OPEN_SOURCE_LEAD)} <a href="{_esc(OPEN_SOURCE_URL)}"{_NEW_TAB} '
    f'style="white-space:nowrap">{_esc(OPEN_SOURCE_LINK_TEXT)}</a>.'
)

# The day /connect's own text last changed (`mcp_routes.CONNECT_TITLE`,
# `CONNECT_DESCRIPTION`, `CONNECT_HTML`), which the sitemap gives as the
# page's `<lastmod>`. The page has no edition behind it, so nothing else can
# tell a crawler it changed: its new title and description (written
# 2026-11-13) shipped on 2026-11-15, and on 2026-11-20 Google's copy was still
# the 3 November one, while the page kept drawing impressions under the old
# title. So the date is the day a change reaches production, not the day
# of its commit.
# `tests/test_mcp_routes.py` pins this date and a digest of those three
# strings as a pair, so an edit there fails until both are set again. The
# `page_shell` chrome around them (nav, footer, canonical, feed link) is left
# out on purpose: it is every page's, and a footer change is not news about
# this one. It lives here, not beside the page, because `archive_routes` (the
# sitemap) does not import the MCP feature.
CONNECT_UPDATED = "2026-12-22"

# What the product is, for someone who has never seen the home page: the
# product's name, then the maintainer's own description, the same words as the
# home page's meta description (his choice, 2026-11-20; "ASI-pilled" for
# "AI-pilled" at his ask, 2026-12-04). His copy: propose a
# change with a before/after, never edit it unasked (CLAUDE.md, "The public site").
SUBSCRIBE_PITCH = (
    "Integuide AI News: a daily email digest of the most important AI "
    "developments from a short-timeline, ASI-pilled perspective."
)


def subscribe_pitch() -> str:
    """A small subscribe form (an email box and a button) for the pages a
    visitor lands on from search or a shared link: an edition and /releases.
    The maintainer, 2026-11-23: "they know what it is! Just a very brief small
    '[email input] Subscribe' is enough". Not on the archive index since
    2026-11-26 (his ask: it read as a stray row under the search box). It posts
    through the home page's own flow (``/api/contact-challenge`` token,
    honeypot, the typo prompt; ``MINI_SUBSCRIBE_SCRIPT``), so the anti-spam
    traps are the same; an edition page drawn for a reader who came from
    their email leaves it out. Page chrome: never part of
    ``render_issue_body``."""
    return (
        '<aside class="mini-subscribe" id="mini-subscribe" aria-label="Subscribe">'
        '<form novalidate>'
        '<input type="email" name="email" placeholder="you@organisation.com" '
        'aria-label="Your email" autocomplete="email" required>'
        '<span aria-hidden="true" style="position:absolute;left:-9999px;width:1px;height:1px;overflow:hidden">'
        '<input type="text" name="contact_ref" value="" tabindex="-1" autocomplete="off"></span>'
        '<button type="submit">Subscribe</button></form>'
        '<p class="msg" role="status" aria-live="polite"></p></aside>'
        + MINI_SUBSCRIBE_SCRIPT
    )


# The home page's signup flow, for subscribe_pitch's small form: the signed
# challenge, the honeypot, and "Did you mean …?" (index.html holds the full
# account of the confirm logic). Its messages are the home page's.
MINI_SUBSCRIBE_SCRIPT = r"""<script>
(function () {
  var box = document.getElementById("mini-subscribe");
  if (!box || !window.fetch) return;
  var form = box.querySelector("form"), input = form.querySelector('input[type="email"]');
  var ref = form.querySelector('input[name="contact_ref"]'), btn = form.querySelector("button");
  var msg = box.querySelector(".msg"), confirmed = false, warned = null;
  function say(t, c) { msg.textContent = t || ""; msg.className = "msg " + (c || ""); }
  input.addEventListener("input", function () {
    var v = input.value.trim().toLowerCase();
    confirmed = !!warned && (v === warned.typed || v === warned.suggested);
  });
  form.addEventListener("submit", function (e) {
    e.preventDefault();
    var email = input.value.trim();
    if (!email) { say("Please enter your email.", "err"); return; }
    btn.disabled = true; say("Subscribing\u2026", "");
    // No token, no post: /subscribe drops a tokenless signup with its normal
    // success reply, so fail VISIBLY here (as index.html does), never fake it.
    fetch("/api/contact-challenge").then(function (r) {
      if (!r.ok) throw new Error("challenge");
      return r.json();
    }).then(function (ch) {
      if (!ch || !ch.token) throw new Error("challenge");
      return fetch("/subscribe", {method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({email: email, confirmed: confirmed, form_ts: ch.token,
                              contact_ref: ref.value || null})});
    }).then(function (res) {
      return res.json().catch(function () { return {}; }).then(function (body) {
        if (body.ok) { say(body.message, "ok"); confirmed = false; warned = null; if (res.status === 200) form.reset(); }
        else if (body.suggestion) {
          var retyped = warned && email.toLowerCase() === warned.typed;
          warned = {typed: email.toLowerCase(), suggested: (body.suggested_email || "").toLowerCase()};
          if (body.suggested_email && !retyped) input.value = body.suggested_email;
          confirmed = true; say(body.suggestion + "  Press Subscribe again to confirm.", "warn");
        } else { say(body.message || "Something went wrong.", "err"); }
      });
    }).catch(function () { say("Couldn\u2019t reach the server \u2014 please try again.", "err"); })
      .then(function () { btn.disabled = false; });
  });
})();
</script>"""


# What a shared link shows beside its title: the square site icon
# (scripts/render_icons.py). Square because the `summary` card and most chat
# unfurls crop to one. index.html names the same file by its production URL.
SHARE_IMAGE_PATH = "/static/icon-512.png"


def page_shell(
    title: str, body: str, *, description: str = "", active: str = "", canonical: str = "",
    og_type: str = "website", published: str = "",
) -> str:
    """Wrap ``body`` HTML in the full site document (head + header nav + footer).

    ``canonical`` is an absolute URL for ``<link rel="canonical">`` + ``og:url``
    — set it on the indexable pages (the archive) so Google folds tracking-param
    and trailing-slash variants into one URL. ``og_type="article"`` with
    ``published`` (an ISO 8601 instant) is for an edition page: a dated piece,
    not a site section."""

    desc_tag = f'<meta name="description" content="{_esc(description)}">' if description else ""
    canonical_tag = (
        f'<link rel="canonical" href="{_esc(canonical)}">\n'
        f'<meta property="og:url" content="{_esc(canonical)}">'
        if canonical else ""
    )
    # Open Graph + twitter:card so shared links unfurl (X renders no card at all
    # without twitter:card; the og: pair pins what other platforms would otherwise
    # take from <title>/description). og:description only when a description exists.
    og_desc_tag = (
        f'<meta property="og:description" content="{_esc(description)}">' if description else ""
    )
    published_tag = (
        f'<meta property="article:published_time" content="{_esc(published)}">'
        if og_type == "article" and published else ""
    )
    # Absolute: an unfurler has no page to resolve a relative URL against.
    share_image = _esc(f"{config.APP_BASE_URL}{SHARE_IMAGE_PATH}")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
{desc_tag}
{canonical_tag}
<meta property="og:type" content="{_esc(og_type)}">
{published_tag}
<meta property="og:site_name" content="Integuide AI News">
<meta property="og:title" content="{_esc(title)}">
{og_desc_tag}
<meta property="og:image" content="{share_image}">
<meta name="twitter:card" content="summary">
<meta name="twitter:image" content="{share_image}">
{FONT_PRELOAD_HTML}
<link rel="stylesheet" href="/static/fonts.css">
<!-- issue.css BEFORE app.css, deliberately: its rules were carved out of app.css
     (to share them with the landing page) from the positions they held there, so
     loading it first preserves the original cascade. Loaded after, `.card h2`
     would start winning ties it used to lose — e.g. against `.src-add h2`. -->
<link rel="stylesheet" href="/static/issue.css">
<link rel="stylesheet" href="/static/app.css">
{ICON_LINK_HTML}
{FEED_LINK_HTML}
{_podcast_head_link()}
</head>
<body>
<main class="wrap">
  <header class="masthead">
    <hr class="rule hair">
    <a class="nameplate" href="/">Integuide <span class="amp">AI</span> News</a>
    <hr class="rule thick">
    <nav class="dateline">
      {top_nav(active)}
    </nav>
    <hr class="rule hair">
  </header>
  {body}
  <footer>
    Integuide AI News is assembled and edited by AI.<br>
    <a href="{SUBSCRIBE_HREF}">Subscribe to the daily digest</a> · <a href="{FEED_PATH}">RSS</a>{_podcast_footer_link()}
    · <a href="{RELEASES_PATH}">AI releases</a>
    · <a href="{FUNDING_PATH}">Funding and fellowships</a>
    · <a href="/connect">Use in ChatGPT or Claude</a>
    · <a href="/privacy">Privacy</a> · <a href="/terms">Terms</a>
    · <a href="{THANKS_URL}"{_NEW_TAB}>Thanks</a><br>
    Built and maintained by <a href="https://hunterjay.com"{_NEW_TAB}>Hunter Jay</a><br>
    {OPEN_SOURCE_FOOTER_HTML}
  </footer>
</main>
</body>
</html>"""


# --- Not found --------------------------------------------------------------


NOT_FOUND_TITLE = "Page not found · Integuide AI News"


def render_not_found(
    message: str = "There is nothing at this address: the link may be mistyped or out of date.",
) -> str:
    """Body HTML for every 404 a person sees: what happened, and the three
    ways on. One body for the app-wide handler (``server.main``) and the
    archive's unknown-edition page, so a dead end always looks like the site."""
    return (
        '<div class="card"><h1>Page not found</h1>'
        f'<p class="empty">{_esc(message)}</p>'
        '<p class="meta"><a href="/">Home</a> · <a href="/archive">Past issues</a>'
        ' · <a href="/sources">Sources</a></p></div>'
    )


EDITION_PENDING_TITLE = "This edition is on its way"


def edition_pending_page() -> str:
    """The page behind an emailed "read this edition on the web" link while
    the broadcast that carries it is still going out (the edition becomes
    public when the last email has left). Says so, instead of "not found"."""
    body = (
        f'<div class="card"><h1>{_esc(EDITION_PENDING_TITLE)}</h1>'
        '<p class="empty">This edition is still being sent to subscribers and '
        "appears here as soon as that finishes, usually within a minute. "
        "Reload this page shortly.</p>"
        '<p class="meta"><a href="/">Home</a> · <a href="/archive">Past issues</a></p></div>'
    )
    return page_shell(EDITION_PENDING_TITLE, body, active="archive")


def not_found_page(message: str | None = None, *, active: str = "") -> str:
    """The whole not-found document (``render_not_found`` in the page shell)."""
    body = render_not_found(message) if message else render_not_found()
    return page_shell(NOT_FOUND_TITLE, body, active=active)


# --- Sources page -----------------------------------------------------------


def _source_link(name: str, url: str) -> str:
    """One source row: a name linking to its homepage (scheme-validated).

    Opens in a new tab like every other outbound link — and the ``↗`` glyph the
    stylesheet appends to ``.src-name`` has always promised exactly that.
    """
    url = _safe_url(url)
    return f'<li><a class="src-name" href="{_esc(url)}"{_ext(url)}>{_esc(name)}</a></li>'


def render_sources_page(
    rss_groups: list[tuple[str, list[tuple[str, str]]]],
    x_accounts: list[tuple[str, str]] | None = None,
) -> str:
    """Body HTML for ``GET /sources`` — the public list of what we monitor.

    ``rss_groups`` is ``[(category_label, [(name, link_url), …]), …]`` and
    ``x_accounts`` is a single ``[(name, profile_url), …]`` list of every X account
    we follow (the route concatenates the official lab/company accounts and the
    individuals) — all assembled from the seed lists by the route, so this stays a
    pure, DB-free render. The page is also honest about the *broader* net we cast
    beyond the named list: a daily web search, trending-topic tagging, and
    prediction-market monitoring.
    """
    x_accounts = x_accounts or []
    total = sum(len(rows) for _, rows in rss_groups) + len(x_accounts)
    # Show a clean round figure (rounded DOWN, so "150+" is always literally true)
    # rather than an oddly-precise count that jiggles as the seed list is tweaked.
    shown = (total // 10) * 10 if total >= 20 else total

    intro = (
        '<div class="sources-intro">'
        "<h1>Our Sources</h1>"
        f'<p class="lede">Every day we check {shown}+ hand-picked sources — the '
        "forums, research organisations, newsletters, and individual voices that "
        "shape how AI capability, safety, and governance actually move — and send "
        "you links to the few things that matter.</p>"
        "</div>"
    )

    # The "we also search broadly" note: a daily open-web keyword search, topic
    # tagging, and prediction-market monitoring sit alongside the named list.
    # It promises only what a reader can find today: the site has no charts
    # and no markets card (both removed 2026-11-15), so it points at neither.
    wide_net = f"""
  <div class="card wide-net">
    <h2>Beyond the list <span class="pill">Wide net</span></h2>
    <p>The named sources below are the core, but they aren't the whole picture.
       Every edition also casts a wider net:</p>
    <ul class="net-points">
      <li><b>Broad web search.</b> We run Google-style keyword searches across the
          open web each day, so a story breaking outside our regular sources still
          gets caught.</li>
      <li><b>Trends.</b> Every item we publish is tagged by topic, so when a
          story is the latest in a run of similar ones, the digest can say so.</li>
      <li><b>Prediction markets.</b> We monitor AI-related
          <a href="https://manifold.markets"{_NEW_TAB}>prediction markets</a> daily. A sharp
          swing is an early-warning signal: we look into what moved it, and the
          notable ones run as stories in the digest.</li>
    </ul>
  </div>"""

    sections = [intro, wide_net]
    for label, rows in rss_groups:
        links = "".join(_source_link(name, url) for name, url in rows)
        sections.append(
            f'<div class="card"><div class="src-cat">{_esc(label)}</div>'
            f'<ul class="src-list">{links}</ul></div>'
        )

    if x_accounts:
        people = "".join(
            f'<li><a href="{_esc(u)}"{_ext(u)}>{_esc(name)}</a></li>'
            for name, u in ((n, _safe_url(url)) for n, url in x_accounts)
        )
        sections.append(
            '<div class="card"><div class="src-cat">On X / Twitter</div>'
            '<p class="src-note">Official lab &amp; company accounts plus the '
            "researchers, engineers, lab leaders, and policy voices we read.</p>"
            f'<ul class="src-people">{people}</ul></div>'
        )

    sections.append(
        '<div class="card src-add"><h2>Missing something?</h2>'
        "<p>This list keeps growing. If we're missing a source you trust, "
        '<a href="/#contact">tell us</a> — or just reply to any digest email.</p></div>'
    )
    sections.append(_raw_feed_signup_card())
    return "".join(sections)


def _raw_feed_signup_card() -> str:
    """The raw-feed signup card at the bottom of /sources.

    Deliberately harder to join than the digest: it lives only on this page,
    leads with what you're getting into (every AI-related item, 150-500 links
    on the week to 2026-11-10, every morning, no curation; the email carries
    what fits under Gmail's clip size and links the rest to ``/raw``), and the
    button stays disabled until an
    explicit "I understand" checkbox is ticked — so nobody lands on the
    firehose by accident. Posts to the same /subscribe endpoint with
    ``list: "raw"``; the typo flow is the landing page's state machine
    (index.html): a "Did you mean …?" prefill confirms on the next click, but a
    deliberately-retyped original is honored, never clobbered back to the
    suggestion.
    """
    return """
  <div class="card rawfeed" id="raw-feed">
    <h2>The raw feed <span class="pill">Firehose</span></h2>
    <p>Everything above, unfiltered. A separate mailing list that sends
       <b>every new AI-related item</b> our pipeline picks up — typically
       150&ndash;500 links every morning, with no curation, ranking
       commentary, or synthesis. The email lists the most relevant, as many
       as Gmail shows without cutting the message off, and links to the rest
       on the web. It exists for people who want to pipe the raw links into
       their own tools and do their own filtering.</p>
    <p>If you just want to stay informed, you almost certainly want the
       <a href="/">curated daily digest</a> instead.</p>
    <form id="raw-form" autocomplete="on" novalidate>
      <label class="ack"><input type="checkbox" id="raw-ack">
        I understand this sends me <b>every</b> AI-related item from <b>all</b>
        sources, every day — not the curated digest.</label>
      <div class="row">
        <input type="email" id="raw-email" name="email" placeholder="you@example.com"
               autocomplete="email" required disabled>
        <button id="raw-btn" type="submit" disabled>Subscribe to the raw feed</button>
      </div>
      <!-- Anti-spam honeypot (ai_news/antispam.py): hidden from sighted users
           and assistive tech, opaque name so autofill never touches it. -->
      <div aria-hidden="true" style="position:absolute; left:-9999px; top:auto; width:1px; height:1px; overflow:hidden;">
        <label for="raw-ref">Leave this field blank</label>
        <input type="text" id="raw-ref" name="contact_ref" value="" tabindex="-1" autocomplete="off">
      </div>
    </form>
    <div id="raw-msg" class="msg" role="status" aria-live="polite"></div>
  </div>
  <script>
  (function(){
    const ack = document.getElementById("raw-ack");
    const form = document.getElementById("raw-form");
    const email = document.getElementById("raw-email");
    const btn = document.getElementById("raw-btn");
    const msg = document.getElementById("raw-msg");
    // Same confirm state machine as the landing page (index.html): retyping
    // the warned original passes through prefixes that must drop confirmation,
    // but landing exactly on either warned address must RESTORE it — otherwise
    // the retype path can never confirm. Any third address gets its own warning.
    let confirmed = false;
    let warned = null; // {typed, suggested} from the last warning
    // Anti-spam token (ai_news/antispam.py): fetched at load, echoed in the
    // POST. The server silently drops tokenless signups as bots, so if the
    // fetch failed we fail visibly at submit rather than fake success.
    let challenge = null;
    async function fetchChallenge(){
      try {
        const res = await fetch("/api/contact-challenge");
        if(res.ok) challenge = await res.json();
      } catch(_){ /* retried at submit time */ }
    }
    fetchChallenge();
    ack.addEventListener("change", () => {
      email.disabled = btn.disabled = !ack.checked;
    });
    email.addEventListener("input", () => {
      const v = email.value.trim().toLowerCase();
      confirmed = !!warned && (v === warned.typed || v === warned.suggested);
    });
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const value = email.value.trim();
      if(!value){ msg.textContent = "Please enter your email."; msg.className = "msg err"; return; }
      btn.disabled = true; msg.textContent = "Subscribing…"; msg.className = "msg";
      try {
        if(!challenge) await fetchChallenge();
        if(!challenge){
          msg.textContent = "Couldn't reach the server — please try again.";
          msg.className = "msg err";
          return;
        }
        const res = await fetch("/subscribe", {
          method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({ email: value, confirmed, list: "raw",
                                 referrer: location.href,
                                 form_ts: challenge.token,
                                 contact_ref: document.getElementById("raw-ref").value || null })
        });
        let body = {}; try { body = await res.json(); } catch(_){}
        if(body.ok){
          msg.textContent = body.message; msg.className = "msg ok";
          confirmed = false; warned = null;
        } else if(body.suggestion){
          // Never prefill over an address we already warned about — a
          // deliberate retype must subscribe the TYPED address, not be
          // clobbered back to the suggestion (see index.html).
          const retyped = warned && value.toLowerCase() === warned.typed;
          warned = { typed: value.toLowerCase(),
                     suggested: (body.suggested_email || "").toLowerCase() };
          if(body.suggested_email && !retyped){ email.value = body.suggested_email; }
          confirmed = true;
          msg.textContent = body.suggestion + "  Press the button again to confirm.";
          msg.className = "msg warn";
        } else {
          msg.textContent = body.message || "Something went wrong.";
          msg.className = "msg err";
        }
      } catch(_){ msg.textContent = "Network error — please try again."; msg.className = "msg err"; }
      finally { btn.disabled = !ack.checked; }
    });
  })();
  </script>"""


# --- Archive index ----------------------------------------------------------


def group_issues_by_month(issues) -> list[tuple[str, list]]:
    """Group issues (already ordered newest-first) into [(month-label, [issue])]."""
    groups: list[tuple[str, list]] = []
    for issue in issues:
        label = _month_label(issue.run_date)
        if not groups or groups[-1][0] != label:
            groups.append((label, []))
        groups[-1][1].append(issue)
    return groups


def render_archive_index(issues) -> str:
    """Body HTML for ``GET /archive`` — the browsable list of past editions.

    A list of editions and nothing else: the "Trends over time" placeholder
    and the "Prediction markets" card that once sat here were hidden on
    2026-06-14 and removed, with ``/api/trends``, on 2026-11-15 (trend charts
    were declined; PLAN.md component 10), and the small subscribe form under
    the search box on 2026-11-26 (the maintainer's ask; the shell's nav and
    footer still link the home page's signup).
    """
    intro = (
        '<div class="archive-intro">'
        '<h1>Past Issues</h1>'
        '<p class="lede">Every edition of the daily digest — the day\'s most '
        'significant AI capability, safety, and governance developments. '
        f'Or see every <a href="{RELEASES_PATH}">AI release, day by day</a>.</p>'
        f'{render_search_form("")}'
        '</div>'
    )
    if not issues:
        return intro + (
            '<div class="card"><p class="empty">No issues have been sent yet — '
            "the archive fills in as the daily digest goes out.</p></div>"
        )

    sections = []
    for label, group in group_issues_by_month(issues):
        rows = []
        for i in group:
            title = _esc(headline(i.subject) or i.run_date.isoformat())
            count = i.item_count
            rows.append(
                f'<li><a class="issue-link" href="/archive/{i.id}">{title}</a>'
                f'<span class="issue-row-meta">{_fmt_date(i.run_date)} · '
                f'{count} item{"s" if count != 1 else ""}</span></li>'
            )
        sections.append(
            f'<div class="month">{_esc(label)}</div>'
            f'<ul class="issues">{"".join(rows)}</ul>'
        )
    body = f'<div class="card">{"".join(sections)}</div>'
    return intro + body


# --- Release timeline -------------------------------------------------------


def render_releases_page(editions) -> str:
    """Body HTML for ``GET /releases``: every listed release, newest first.

    ``editions`` is the visible editions that carry a release register, newest
    first: anything with ``id``, ``run_date`` and ``releases`` (an ``Issue``,
    or the rows ``archive_routes._release_editions`` builds, whose lines
    carry their later ``updates``).
    Grouped by month, then by day: the date stands once beside a day's
    releases, linked to that day's edition, and each release is a block
    (``_release_block``). Buttons under the intro jump to each month. A dated
    list on purpose, with no chart and no filter: on 2026-11-15 only 11 of the
    61 production lines carried a score and 22 a price, and the kind tag is
    free text ("speech" beside "voice"), shown as stored.
    """
    months = []  # (anchor id, label, release count, day rows)
    for label, group in group_issues_by_month(editions):
        days, count = [], 0
        for edition in group:
            entries = _issue_releases(edition)
            if not entries:
                continue
            count += len(entries)
            d = edition.run_date
            days.append(
                '<div class="rel-day"><div class="rel-when">'
                f'<a href="/archive/{edition.id}" title="Read that day’s edition">'
                f'<span class="rel-dow">{d:%a}</span> '
                f'<time datetime="{d.isoformat()}">{d.day} {d:%b}</time></a></div>'
                f'<div class="rel-items">{"".join(_release_block(e) for e in entries)}</div></div>'
            )
        if days:
            months.append((f"m-{group[0].run_date:%Y-%m}", label, count, days))

    jump = ""
    if len(months) > 1:
        jump = '<nav class="rel-jump" aria-label="Jump to month">' + "".join(
            f'<a href="#{anchor}">{_esc(label)} <span>{count}</span></a>'
            for anchor, label, count, _ in months
        ) + "</nav>"
    intro = (
        '<div class="archive-intro">'
        "<h1>AI releases, day by day</h1>"
        '<p class="lede">Every model and product the daily digest has listed as '
        "a notable release, newest first. Scores are the Artificial Analysis "
        "Intelligence Index (AA Index) and prices are per million tokens, both "
        "as they stood on launch day; a release showing neither had none "
        "published that day. What a later edition learned about a release is "
        "added under it, dated, with its source.</p>"
        f"{jump}</div>"
    )
    if not months:
        return intro + subscribe_pitch() + (
            '<div class="card"><p class="empty">No releases have been listed yet — '
            "this page fills in as the daily digest goes out.</p></div>"
        )
    sections = "".join(
        f'<section class="rel-month" id="{anchor}"><div class="rel-month-head">'
        f"<h2>{_esc(label)}</h2><span>{count} release{'' if count == 1 else 's'}</span></div>"
        f'{"".join(days)}</section>'
        for anchor, label, count, days in months
    )
    return (
        intro
        + f'<div class="card releases timeline">{sections}</div>'
        + subscribe_pitch()
        + '<a class="backlink" href="/archive">← All past issues</a>'
    )


# --- Funding and Fellowships (/grants) ---------------------------------------


def _funding_name(url: str | None, name: str) -> str:
    """An opportunity's name as HTML, linked to its page when that URL passes
    the scheme allowlist. The one place the edition's line and the /grants
    block get their link."""
    safe = _safe_url(url)
    text = _esc((name or "").strip())
    if safe == "#":
        return f'<span class="rel-name">{text}</span>'
    return f'<a class="rel-name" href="{_esc(safe)}"{_ext(safe)}>{text}</a>'


def _grant_who(note: str) -> str:
    """Who an opportunity is for, to stand beside the label "For": the note
    without the "for" (or "open to") it opens with."""
    for opening in ("for ", "open to "):
        if note.lower().startswith(opening):
            note = note[len(opening):].lstrip()
            break
    return note[:1].upper() + note[1:]


def _grant_row(row, *, closed: bool = False) -> str:
    """One opportunity on /grants: the kind tag top right, the name, the
    funder, then one labelled line per fact, always in this order: the
    deadline, the amount, the length, where, who it is for. A fact the page
    didn't give has no line, and no word in its place. ``row`` is a
    ``funding_opportunities`` row or anything with its display attributes.

    The deadline reads "Wed 27 Jan 2027" or "Rolling" in every row, and opens
    the page's own sentence (a ``<details>``, no script), which is where a time
    of day or a time zone appears. A closed row's date is the day it closed
    (``funding.closed_on``), with the sentence only when that is the date the
    sentence gave. Third-party text throughout: every span escaped."""
    def text(field: str) -> str:
        return (getattr(row, field, "") or "").strip()

    deadline = funding_deadline(row.deadline)
    d = funding.closed_on(row) if closed else deadline
    when = (f'<time datetime="{d.isoformat()}">{d:%a} {d.day} {d:%b %Y}</time>' if d
            else _esc(FUNDING_ROLLING) if row.rolling else "")
    quote = text("deadline_quote") if d == deadline else ""
    if when and quote:
        when = (f'<details><summary title="What the page says">{when}</summary>'
                f'<p class="grant-quote">“{_esc(quote)}”</p></details>')
    facts = "".join(
        f'<div class="grant-{key}"><dt>{label}</dt><dd>{value}</dd></div>'
        for key, label, value in (
            ("when", "Closed" if closed else "Deadline", when),
            ("size", "Amount", _esc(text("size"))),
            ("length", "Length", _esc(text("length"))),
            ("place", "Where", _esc(text("place"))),
            ("who", "For", _esc(_grant_who(text("note")))),
        ) if value)
    kind, funder = text("kind"), text("funder")
    return (
        '<article class="grant">'
        + (f'<span class="rel-kind">{_esc(kind)}</span>' if kind else "")
        + f'<h3 class="rel-title">{_funding_name(row.url, row.name)}</h3>'
        + (f'<p class="grant-funder">{_esc(funder)}</p>' if funder else "")
        + (f'<dl class="grant-facts">{facts}</dl>' if facts else "")
        + "</article>"
    )


def _grant_group(anchor: str, label: str, rows, *, closed: bool = False) -> str:
    return (
        f'<section class="rel-month" id="{anchor}"><div class="rel-month-head">'
        f"<h2>{_esc(label)}</h2><span>{len(rows)}</span></div>"
        f'{"".join(_grant_row(r, closed=closed) for r in rows)}</section>'
    )


def _grants_href(filters: Filters, **change) -> str:
    """/grants under ``filters`` with ``change`` made to them, the empty ones
    left out, landing on the controls so a tap keeps the reader's place."""
    chosen = [(k, v) for k, v in asdict(replace(filters, **change)).items() if v]
    return FUNDING_PATH + (f"?{urlencode(chosen)}" if chosen else "") + "#filters"


def _grants_controls(filters: Filters, kinds) -> str:
    """The search box, the Type row and the Sort by row over the list: plain
    links and a plain form, like the archive search's
    (``_search_options_html``), so a choice is one tap, a link that can be
    shared, and needs no JavaScript. Each keeps the others. ``kinds`` are the
    kinds listed now; a type none of them counts as is no option."""
    def row(title: str, field: str, options: dict[str, str]) -> str:
        now = getattr(filters, field)
        links = "".join(
            f'<b aria-current="true">{_esc(label)}</b>' if value == now else
            f'<a href="{_esc(_grants_href(filters, **{field: value}))}" rel="nofollow">{_esc(label)}</a>'
            for value, label in options.items())
        return f'<p><span class="opts-label">{title}</span><span class="opts">{links}</span></p>'

    listed = {funding_filter.COUNTS_AS.get(k) for k in kinds} | {filters.kind}
    keep = "".join(
        f'<input type="hidden" name="{name}" value="{_esc(value)}">'
        for name, value in asdict(filters).items() if value and name != "q")
    return (
        '<div id="filters">'
        f'<form class="archive-search" action="{FUNDING_PATH}#filters" method="get" role="search">'
        f'<input type="search" name="q" value="{_esc(filters.q)}" placeholder="PhD, London…" '
        f'aria-label="Search funding and fellowships" maxlength="{archive_search.QUERY_MAX_CHARS}">'
        f'{keep}<button type="submit">Search</button></form>'
        '<div class="search-opts">'
        + row("Type", "kind", {"": "All", **{k: v for k, v in funding_filter.KINDS.items()
                                             if k in listed}})
        + row("Sort by", "sort", funding_filter.SORTS)
        + "</div></div>"
    )


def render_grants_page(open_rows, closed_rows, filters: Filters = Filters()) -> str:
    """Body HTML for ``GET /grants``: every opportunity an edition has listed
    that answers ``filters``' words and type (all of them when it has none).

    ``open_rows`` and ``closed_rows`` are ``funding_opportunities`` rows (or
    anything with the same display attributes), split already by
    ``funding.state`` (this renderer decides nothing about what is open).
    Open ones come first, by closing date: those with a date under their
    month ("Closing in January 2027"), then Rolling, then "No closing date
    given" (the page gave no date we could check). Sorted by amount
    (``funding_filter.by_amount``) they are one list, the largest first, then
    "No amount given". Closed last either way, in the order given
    (``funding.public_rows``: most recently closed first), each with the date
    it closed. Every row is one ``_grant_row``, so each fact is in the same
    order and the same format in every section. An order hides nothing.
    """
    opened = funding_filter.apply(filters, open_rows)
    closed = funding_filter.apply(filters, closed_rows)

    groups = []
    if filters.sort == "amount":
        said, unsaid = funding_filter.by_amount(opened)
        if said:
            groups.append(_grant_group("by-amount", "Largest first", said))
        if unsaid:
            groups.append(_grant_group("no-amount", "No amount given", unsaid))
    else:
        dated = [r for r in opened if funding_deadline(r.deadline)]
        months: dict[str, list] = {}
        for r in sorted(dated, key=lambda r: (funding_deadline(r.deadline), r.name.lower())):
            months.setdefault(f"{funding_deadline(r.deadline):%B %Y}", []).append(r)
        for label, rows in months.items():
            d = funding_deadline(rows[0].deadline)
            groups.append(_grant_group(f"m-{d:%Y-%m}", f"Closing in {label}", rows))
        undated = [r for r in opened if not funding_deadline(r.deadline)]
        for anchor, label, rows in (
            ("rolling", "Rolling", [r for r in undated if r.rolling]),
            ("no-date", "No closing date given", [r for r in undated if not r.rolling]),
        ):
            if rows:
                groups.append(_grant_group(anchor, label, sorted(rows, key=lambda r: r.name.lower())))
    if closed:
        groups.append('<div class="grants-closed">'
                      + _grant_group("closed", "Closed", closed, closed=True) + "</div>")

    intro = f'<div class="archive-intro"><h1>{_esc(FUNDING_HEADING)}</h1></div>'
    if not open_rows and not closed_rows:
        return intro + subscribe_pitch() + (
            '<div class="card"><p class="empty">Nothing is listed yet.</p></div>'
        )
    summary = ""
    if filters.q or not groups:   # a search, or a type that lists nothing
        n = len(opened)
        summary = (
            f'<p class="search-summary"><b>{n} of {len(open_rows)}</b> open '
            f'{"matches" if n == 1 else "match"}. '
            f'<a href="{_esc(_grants_href(Filters(sort=filters.sort)))}">Clear</a></p>')
    return (
        intro
        + '<div class="card timeline grants">'
        + _grants_controls(filters, {r.kind for r in [*open_rows, *closed_rows]})
        + summary + "".join(groups) + "</div>"
        + subscribe_pitch()
        + '<a class="backlink" href="/archive">← All past issues</a>'
    )


# --- Raw feed ---------------------------------------------------------------


def _raw_row(n: int, item) -> str:
    """Row ``n`` of the raw-feed page, made of the pieces the email's row is
    made of (``raw_feed.display_title``, ``_fmt_source``,
    ``raw_feed._snippet_under``), so the two cannot disagree about a title, an
    attribution or whether a snippet says anything new. The URL is a stored
    third-party string: one that fails the allowlist is listed as plain text.
    ``id="n<row>"`` is the anchor the email's "+N more on the web" link names.
    """
    shown = raw_feed.display_title(item)
    title = _esc(shown or "(untitled)")
    url = _safe_url(item.url)
    head = f'<a href="{_esc(url)}"{_ext(url)}>{title}</a>' if url != "#" else f"<span>{title}</span>"
    src = _fmt_source(item)
    if src:
        head += f' <span class="raw-src">— {_esc(src)}</span>'
    snippet = raw_feed._snippet_under(item, shown)
    if snippet:
        head += f'<span class="raw-snip">{_esc(snippet)}</span>'
    return f'<li id="n{n}">{head}</li>'


def render_raw_page(run_date: date, items) -> str:
    """Body HTML for ``GET /raw`` and ``/raw/<date>``: the web copy of one
    day's raw-feed email (``raw_feed.sent_items``, already in the email's
    order, ``.source`` loaded). The whole list, numbered as the email numbers
    it; the email carries only as many rows as fit under Gmail's clip size and
    links here for the rest."""
    count = f"{len(items)} item{'s' if len(items) != 1 else ''}"
    intro = (
        '<div class="archive-intro">'
        f"<h1>Raw feed, {_esc(_fmt_date(run_date))}</h1>"
        f'<p class="lede">{count}: every new AI-related item our sources '
        "carried that day, most relevant first, with no curation. This is the "
        "full list behind that morning’s raw-feed email. The readable, curated "
        'digest is on the <a href="/">home page</a>.</p>'
        '<p class="meta"><a href="/sources#raw-feed">Get the raw feed by email</a></p>'
        "</div>"
    )
    rows = "".join(_raw_row(n, item) for n, item in enumerate(items, 1))
    return intro + f'<div class="card"><ol class="raw-list">{rows}</ol></div>'


# --- Archive search ---------------------------------------------------------


_SORT_LABELS = {"newest": "Newest first", "oldest": "Oldest first", "relevance": "Best match"}


def _search_params(*, sort: str = "", range_key: str = "", section: str = "") -> list[tuple[str, str]]:
    """The non-default search options as URL parameters, in URL order."""
    return [(name, value) for name, value in (
        ("sort", sort if sort != archive_search.SORTS[0] else ""),
        ("range", range_key),
        ("section", section),
    ) if value]


def _search_href(query: str, *, page: int = 1, **options) -> str:
    """A results URL with the defaults left out, so the usual one is ``?q=…``.
    ``options`` are ``_search_params``' (sort, range_key, section)."""
    params = [("q", query), *_search_params(**options)]
    if page > 1:
        params.append(("page", str(page)))
    return "/archive/search?" + urlencode(params)


def render_search_form(query: str, *, autofocus: bool = False, **options) -> str:
    """The one search box, shared by the index and the results page. A plain
    GET form so a search is a shareable URL and works without JavaScript.
    A new search keeps the reader's chosen order, date range and section —
    each shown as the active option above the results — so they ride as
    hidden fields."""
    focus = " autofocus" if autofocus else ""
    keep = "".join(
        f'<input type="hidden" name="{name}" value="{_esc(value)}">'
        for name, value in _search_params(**options)
    )
    return (
        '<form class="archive-search" action="/archive/search" method="get" role="search">'
        f'<input type="search" name="q" value="{_esc(query)}" '
        'placeholder="Search past editions — a word, a name, or a &quot;quoted phrase&quot;" '
        f'aria-label="Search past editions" maxlength="200" required{focus}>'
        f'{keep}<button type="submit">Search</button>'
        "</form>"
    )


def _snippet_html(segments) -> str:
    """``(text, is_match)`` segments → escaped HTML with hits in ``<mark>``."""
    return "".join(
        f"<mark>{_esc(seg)}</mark>" if hit else _esc(seg) for seg, hit in segments
    )


def _text_fragment(passage) -> str:
    """A ``#:~:text=`` fragment naming the passage's heading as the edition
    page prints it, so following a result scrolls to that passage and
    highlights it. Browsers without text fragments (or a heading the page
    words differently) just open the edition at the top. Its first dozen
    words are plenty to be unique; a Quick Take's first line (the search row
    joins its lines with " | ", the page breaks them)."""
    if passage.kind in ("subject", "intro"):
        return ""
    words = passage.heading.split(" | ")[0].split()[:12]
    if not words:
        return ""
    # quote() leaves "-" alone, but in a text directive a leading or
    # trailing "-" marks a prefix/suffix context, so it is escaped too.
    return "#:~:text=" + quote(" ".join(words), safe="").replace("-", "%2D")


_HIT_HEADING_CHARS = 110


def _search_result(hit) -> str:
    doc = hit.doc
    href = f"/archive/{_esc(doc.issue_id)}"
    rows = []
    for ph in hit.hits:
        p = ph.passage
        heading = _esc(_truncate(p.heading, _HIT_HEADING_CHARS))
        # A snippet that only repeats a heading shown whole says nothing new
        # ("Mistral Large 4 / Mistral Large 4"); under a cut heading it can
        # show the hit the cut hid, so it stays.
        snippet = ("" if ph.repeats_heading and len(p.heading) <= _HIT_HEADING_CHARS
                   else f'<p class="hit-snippet">{_snippet_html(ph.snippet)}</p>')
        # The heading opens the edition at the passage (that is what the
        # reader is looking for); the original piece is a quiet trailing link
        # when there is one.
        src = ""
        if p.url:
            url = _safe_url(p.url)
            if url != "#":
                src = f' <a class="src-out" href="{_esc(url)}"{_ext(url)}>source ↗</a>'
        rows.append(
            f'<li class="hit hit-{_esc(p.kind)}">'
            f'<span class="hit-kind">{_esc(p.label)}</span>'
            f'<a class="hit-head" href="{href}{_esc(_text_fragment(p))}">{heading}</a>{src}'
            f'{snippet}</li>'
        )
    if hit.more:
        rows.append(
            f'<li class="hit-more"><a href="{href}">+{hit.more} more '
            f'match{"es" if hit.more != 1 else ""} in this edition</a></li>'
        )
    hits = f'<ul class="hits">{"".join(rows)}</ul>' if rows else ""
    return (
        '<li class="result">'
        f'<a class="issue-link" href="{href}">{_esc(headline(doc.subject) or doc.run_date.isoformat())}</a>'
        f'<span class="issue-row-meta">{_fmt_date(doc.run_date)}</span>'
        f"{hits}</li>"
    )


def _search_options_html(query: str, options: dict, *,
                         with_sort: bool, ranked: bool = True, result=None) -> str:
    """The "When", "Section" and "Sort" rows above the results: plain links,
    so a change is one click, a shareable URL, and needs no JavaScript. Each
    link changes its own option and keeps the other two.

    When the query's own ``after:``/``before:``/``in:`` bound the range,
    "Any time" is not the current option: it links to the words with those
    operators removed, and is left out when the operators are all there is."""

    def link(label: str, href: str) -> str:
        return f'<a href="{_esc(href)}" rel="nofollow">{_esc(label)}</a>'

    def opt(label: str, name: str, value: str) -> str:
        if options[name] == value:
            return f'<b aria-current="true">{_esc(label)}</b>'
        return link(label, _search_href(query, **{**options, name: value}))

    def row(title: str, links: list[str]) -> str:
        return f'<p><span class="opts-label">{title}</span><span class="opts">{"".join(links)}</span></p>'

    if result is not None and result.dates.bounded:
        any_time = [link("Any time", _search_href(result.words, **{**options, "range_key": ""}))] if result.words else []
    else:
        any_time = [opt("Any time", "range_key", "")]
    rows = [
        row("When", any_time + [
            opt(label, "range_key", key) for key, (label, _days) in archive_search.RANGES.items()
        ]),
        row("Section", [opt("All", "section", "")] + [
            opt(label, "section", key) for key, (label, _noun, _kinds) in archive_search.SECTIONS.items()
        ]),
    ]
    if with_sort:
        rows.append(row("Sort", [
            opt(_SORT_LABELS[s], "sort", s) for s in archive_search.SORTS
            if s != "relevance" or ranked  # a date-only listing has nothing to rank
        ]))
    return f'<div class="search-opts">{"".join(rows)}</div>'


def _range_phrase(result, range_key: str) -> str:
    """The summary's date clause: "from the past month", "from 1 Aug 2026 to
    31 Aug 2026", "since …", "up to …", or "" for any time. A preset reads as
    its name unless the query's own operators narrowed it."""
    if range_key and not result.dates.bounded:
        return f"from the {archive_search.RANGES[range_key][0].lower()}"
    lo, hi = result.date_from, result.date_to
    if lo and hi:
        return f"on {_fmt_date(lo)}" if lo == hi else f"from {_fmt_date(lo)} to {_fmt_date(hi)}"
    if lo:
        return f"since {_fmt_date(lo)}"
    if hi:
        return f"up to {_fmt_date(hi)}"
    return ""


# "Show more" without a page load: fetch the next results page, move its
# editions into this list and its own "Show more" link (if any) into this
# one's place. Each page is its own request, so an edition sent between two
# clicks shifts a newest-first list down by one; an edition already listed
# is skipped rather than shown twice. Any failure (a 429, a dropped
# connection) falls back to following the link, which is a complete page of
# its own.
_SHOW_MORE_JS = """<script>
(function(){
  document.addEventListener("click", async function(e){
    const a = e.target.closest("a.search-more");
    if(!a || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    if(a.dataset.busy) return;
    a.dataset.busy = "1"; a.textContent = "Loading…";
    try {
      const res = await fetch(a.href);
      if(!res.ok) throw new Error(res.status);
      const page = new DOMParser().parseFromString(await res.text(), "text/html");
      const list = document.querySelector("ul.results");
      const fetched = Array.from(page.querySelectorAll("ul.results > li"));
      if(!list || !fetched.length) throw new Error("empty");
      const edition = li => { const t = li.querySelector("a.issue-link"); return t && t.getAttribute("href"); };
      const seen = new Set(Array.from(list.children, edition));
      const added = fetched.filter(li => !seen.has(edition(li)));
      added.forEach(li => list.appendChild(document.adoptNode(li)));
      const next = page.querySelector("a.search-more");
      if(next) a.replaceWith(document.adoptNode(next)); else a.remove();
      if(added.length) added[0].querySelector("a").focus({preventScroll: true});
    } catch(_){ location.href = a.href; }
  });
})();
</script>"""


def _suggestion_html(result, options: dict) -> str:
    """ "Did you mean <the corrected words>?" — the corrected words bold."""
    fixed = archive_search.parse_date_filters(result.suggestion)[0]
    typed, words = result.words.split(), fixed.split()
    shown = " ".join(
        f"<b>{_esc(w)}</b>" if w != t else _esc(w) for w, t in zip(words, typed)
    ) if len(words) == len(typed) else _esc(fixed)
    href = _search_href(result.suggestion, **options)
    return f'<p class="search-suggest">Did you mean <a href="{_esc(href)}">{shown}</a>?</p>'


def _or_list(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])}, or {items[-1]}"


def render_archive_search(query: str, result, *, error: str = "", sort: str = "",
                          range_key: str = "", section: str = "") -> str:
    """Body HTML for ``GET /archive/search``: the box, the When/Section/Sort
    options, then one page of matching editions (newest first by default)
    with the passages that matched highlighted, and a "Show more" link to the
    next page; on a miss caused by a typo, a "Did you mean". ``result`` is
    ``None`` when no query was given (the page is just the box), or when
    ``error`` explains why the search didn't run (our text, shown in its
    place)."""
    sort = sort or archive_search.SORTS[0]
    options = {"sort": sort, "range_key": range_key, "section": section}
    noun = archive_search.SECTIONS[section][1] if section else ""
    intro = (
        '<div class="archive-intro">'
        '<h1>Search Past Issues</h1>'
        '<p class="lede">Every word of every edition — stories, quick takes, '
        'check-ins and the Vibes column. Quote a phrase for an exact match; '
        'bare words also find their common synonyms. Narrow by date with '
        '<code>after:2026-08</code>, <code>before:2026-09-15</code> or '
        '<code>in:2026-07</code>.</p>'
        f'{render_search_form(query, autofocus=not query, **options)}'
        '</div>'
    )
    back = '<a class="backlink" href="/archive">← All past issues</a>'
    if result is None or result.empty:
        hint = _esc(error) if error else (
            "Try a topic (<i>export controls</i>), a lab (<i>DeepMind</i>), or a "
            "phrase in quotes (<i>&quot;prompt injection&quot;</i>)."
            if not query else
            "That search had no usable words — try a topic, a name, or a quoted phrase."
        )
        if result is not None and result.dates.ignored:
            hint += " " + _ignored_dates_html(result)
        return intro + f'<div class="card"><p class="empty">{hint}</p>{back}</div>'

    n = result.total
    count = f"{n} edition{'s' if n != 1 else ''}"
    if when := _range_phrase(result, range_key):
        count += f" {when}"
    where = f" in {noun}" if noun else ""
    if result.terms:
        verb = "matches" if n == 1 else "match"
        summary = f'<p class="search-summary">{count} {verb} <b>{_esc(result.words)}</b>{where}.'
    else:  # a date-only listing: the editions that have the section
        summary = f'<p class="search-summary">{count}{f" with {noun}" if noun else ""}.'
    if result.offset and result.editions:
        summary += (
            f" Showing {result.offset + 1}–{result.offset + len(result.editions)}."
        )
    if result.expansions:
        also = ", ".join(_esc(v) for v in result.expansions)
        summary += f' <span class="search-also">Also matched: {also}.</span>'
    if result.dates.ignored:
        summary += " " + _ignored_dates_html(result)
    summary += "</p>"
    opts = _search_options_html(query, options, with_sort=n > 1,
                                ranked=bool(result.terms), result=result)

    if not result.editions:
        lo, hi = result.date_from, result.date_to
        if lo and hi and lo > hi:
            empty = (f"Those dates don’t overlap: the range starts on {_fmt_date(lo)} "
                     f"but ends on {_fmt_date(hi)}.")
        elif n:
            first = _search_href(query, **options)
            empty = f'No more results. <a href="{_esc(first)}">Back to the first page</a>.'
        elif not result.terms:
            empty = "No edition in that date range" + (f" has {noun}." if noun else ".")
        else:
            tries = ["fewer words", "a different spelling"]
            if range_key or result.dates.bounded:
                tries.append("a wider date range")
            if section:
                tries.append("all sections")
            empty = f"No edition matches every word{where}. Try {_or_list(tries)}."
        suggest = _suggestion_html(result, options) if result.suggestion else ""
        return intro + (
            f'<div class="card">{opts}{summary}{suggest}<p class="empty">{empty}</p>{back}</div>'
        )

    items = "".join(_search_result(h) for h in result.editions)
    more = ""
    if result.remaining:
        page = result.offset // archive_search.PAGE_SIZE + 2
        href = _search_href(query, page=page, **options)
        more = (f'<a class="search-more" href="{_esc(href)}" rel="nofollow">'
                f"Show more results ({result.remaining} left)</a>{_SHOW_MORE_JS}")
    return intro + (
        f'<div class="card">{opts}{summary}<ul class="results">{items}</ul>{more}{back}</div>'
    )


def _ignored_dates_html(result) -> str:
    bad = ", ".join(f"<b>{_esc(t)}</b>" for t in result.dates.ignored)
    return (f'<span class="search-also">Couldn’t read the date in {bad} — dates look '
            "like <code>2026</code>, <code>2026-08</code> or <code>2026-08-15</code>.</span>")


# --- Single issue view ------------------------------------------------------


def _pager_side(issue, *, direction: str) -> str:
    """One side of the prev/next pager: the one word, linked (the
    maintainer, 2026-11-24: "just the word 'Newer' and 'Older'"; the titles
    are in the "Around this edition" list under it). ``issue`` may be None
    (no neighbour): the word, greyed."""
    if issue is None:
        return f'<span class="disabled"><span class="dir">{direction}</span></span>'
    return f'<a href="/archive/{issue.id}"><span class="dir">{direction}</span></a>'



def _ref_link(lk: dict) -> str:
    """One check-in follow-up link as a trailing reference (scheme-allowlisted,
    opened in a new tab like every other third-party link)."""
    url = _safe_url(lk["url"])
    return f'<a href="{_esc(url)}"{_ext(url)}>{_esc(lk.get("title") or lk["url"])}</a>'


def _quiet_link(ci: dict) -> str:
    """One quiet check-in story as a bare linked headline — no note, no
    follow-up links (the "No significant updates" sub-heading says why)."""
    title = _esc(_checkin_story_title(ci))
    url = _safe_url(ci.get("url"))
    return f'<a href="{_esc(url)}"{_ext(url)}>{title}</a>' if url != "#" else title


def _render_checkins(issue) -> str:
    """The retrospective "N Days On" sections for the archive issue page (or '').

    Mirrors the email parts (digest.py owns the shared accessors): the heading
    links the label to the target edition's own archive page (our stored issue
    id — never model text), then one numbered entry per story — original
    headline hyperlinked, the what-happened-since note with its follow-up links
    hyperlinked inline on the words they belong to, and any leftover
    allowlisted link as a trailing reference. Legacy (pre-2026-07-29) entries
    keep the prose-blob form.
    """
    sections: list[str] = []
    for c in _issue_checkins(issue):
        tid = (c.get("target_issue_id") or "").strip()
        significant, quiet = _split_checkin_items(c)
        if significant or quiet:
            label = _esc(_checkin_label(c))
            head = f'<a href="/archive/{_esc(tid)}">{label}</a>' if tid else label
            body: list[str] = []
            # Sub-heading gating mirrors the email surfaces: "Significant
            # updates" only when a quiet list follows; the quiet heading
            # always (it explains the prose-free links under it).
            if significant and quiet:
                body.append(
                    f'<p class="ci-sub">{_esc(CHECKIN_SIGNIFICANT_HEADING)}</p>'
                )
            lis: list[str] = []
            for ci in significant:
                title = _esc(_checkin_story_title(ci))
                orig = _safe_url(ci.get("url"))
                item_head = (
                    f'<a href="{_esc(orig)}"{_ext(orig)}>{title}</a>' if orig != "#" else title
                )
                refs = " · ".join(
                    _ref_link(lk) for lk in _checkin_trailing_links(ci)
                )
                refs_html = f'<p class="refs">{refs}</p>' if refs else ""
                lis.append(
                    f'<li><p class="ci-head">{item_head}</p>'
                    f"<p><em>What happened since:</em> "
                    f"{checkin_update_html(ci, link_attrs=_NEW_TAB)}</p>"
                    f"{refs_html}</li>"
                )
            if lis:
                body.append(f'<ol class="ci-items">{"".join(lis)}</ol>')
            if quiet:
                body.append(f'<p class="ci-sub">{_esc(CHECKIN_QUIET_HEADING)}</p>')
                # One story per line, numbering continued from the significant
                # list (start=) — the two sub-lists are one story list.
                qlis = "".join(f"<li>{_quiet_link(ci)}</li>" for ci in quiet)
                body.append(
                    f'<ol class="ci-quiet" start="{len(significant) + 1}">{qlis}</ol>'
                )
            sections.append(
                f'<div class="checkin"><h2 class="section-h">'
                f"{_esc(CHECKIN_HEADING_PREFIX)}{head}</h2>{''.join(body)}</div>"
            )
            continue
        refs_l: list[str] = []
        if tid:
            refs_l.append(
                f'<a href="/archive/{_esc(tid)}">Our {_esc(_checkin_edition_date(c))} '
                "edition</a>"
            )
        refs_l.extend(_ref_link(lk) for lk in _checkin_links(c))
        refs_html = f'<p class="refs">{" · ".join(refs_l)}</p>' if refs_l else ""
        sections.append(
            f'<div class="checkin"><h2 class="section-h">{_esc(_checkin_heading(c))}</h2>'
            f'<p>{_esc(c["text"].strip())}</p>{refs_html}</div>'
        )
    return "".join(sections)


def _render_quick_takes(issue) -> str:
    """The 'Quick takes' quote cards for the archive issue page (or '').

    The stored URLs/quotes are third-party (tweets, shortform posts), so every
    span is escaped and the href runs the scheme allowlist like a news item.
    """
    takes = _issue_quick_takes(issue)
    if not takes:
        return ""
    cards: list[str] = []
    for qt in takes:
        quote = quote_html((qt.get("quote") or qt.get("title") or "").strip(),
                           nested_attr=' class="nested"')
        image_text = card_image_text(qt)
        if image_text:
            quote += (f'<p class="img-label">{_esc(IMAGE_TEXT_LABEL)}</p>'
                      + quote_html(image_text, p_attr=' class="nested"',
                                   nested_attr=' class="nested"'))
        url = _safe_url(qt.get("url"))
        attribution = _esc(_quick_take_attribution(qt))
        link = f'<a href="{_esc(url)}"{_ext(url)}>View post</a>' if url != "#" else ""
        meta = " · ".join(p for p in (attribution, link) if p)
        meta_html = f'<div class="src">{meta}</div>' if meta else ""
        note = f'<p class="note">{_esc(qt.get("blurb"))}</p>' if qt.get("blurb") else ""
        cards.append(
            f'<blockquote><div class="quote">{quote}</div>{meta_html}{note}</blockquote>'
        )
    return (
        '<div class="qtakes"><h2 class="section-h">Quick takes</h2>'
        f'{"".join(cards)}</div>'
    )


def _render_icymi(issue) -> str:
    """The 'In case you missed it' entries for the archive issue page (or '').

    Drawn with the news list's own row markup (title / blurb with inline links
    / source line) inside an unnumbered ``ol.items``, under a first-published
    kicker above the title. Third-party spans escaped, the href gated by the
    scheme allowlist, outbound links opening in a new tab — as every item.
    """
    entries = _issue_icymi(issue)
    if not entries:
        return ""
    rows: list[str] = []
    for e in entries:
        it = _icymi_item(e)
        url = _safe_url(it.url)
        blurb = (
            f'<p class="blurb">{blurb_html(it, link_attrs=_NEW_TAB)}</p>'
            if it.blurb else ""
        )
        when = _icymi_published(e)
        when_html = f'<div class="src when">{_esc(when)}</div>' if when else ""
        src = _fmt_source(it)
        src_html = f'<div class="src">{_esc(src)}</div>' if src else ""
        rows.append(
            f'<li>{when_html}<a class="title" href="{_esc(url)}"{_ext(url)}>{_esc(it.title)}</a>'
            f"{blurb}{src_html}</li>"
        )
    return (
        '<div class="icymi"><h2 class="section-h">In case you missed it</h2>'
        f'<ol class="items">{"".join(rows)}</ol></div>'
    )


def _release_name_and_thread(e: dict) -> tuple[str, str]:
    """A release's name as HTML (linked to its announcement when that URL
    passes the scheme allowlist) and its thread URL ("" when it has none or
    it fails the allowlist). The one place both layouts of a release
    (``_release_row``, ``_release_block``) get their links, so neither can
    link something the other would refuse."""
    # _safe_url collapses a non-http(s) url to a dead "#" — so an unsafe
    # name stays unlinked, and an absent thread gets no link at all.
    url = _safe_url(e.get("url"))
    name = _esc((e.get("name") or "").strip() or e["url"])
    name_html = (
        f'<a class="rel-name" href="{_esc(url)}"{_ext(url)}>{name}</a>'
        if url != "#" else f'<span class="rel-name">{name}</span>'
    )
    thread = _safe_url(e.get("thread_url")) if e.get("thread_url") else "#"
    return name_html, "" if thread == "#" else thread


def _release_row(e: dict) -> str:
    """One release as a single line, without its ``li``: the name linked to
    its announcement, a "thread" link, the figure fields (kind tag as stored,
    score, price), then the note. The edition's own register (email-shaped:
    compact, inside the edition). Spans escaped, both hrefs gated by the
    scheme allowlist, outbound links opening in a new tab.
    """
    name_html, thread = _release_name_and_thread(e)
    parts = [name_html]
    if thread:
        parts.append(f'<a class="rel-thread" href="{_esc(thread)}"{_ext(thread)}>thread</a>')
    parts += [f'<span class="rel-fig">{_esc(f)}</span>' for f in _release_figures(e)]
    note = (e.get("note") or "").strip()
    note_html = f' <span class="rel-note">— {_esc(note)}</span>' if note else ""
    return f'{" · ".join(parts)}{note_html}'


def _release_block(e: dict) -> str:
    """One release as a block, for the /releases timeline: the name as a
    heading with the kind tag beside it (as stored), the note as a sentence
    under it, then one labelled line of whatever facts the line carries (score,
    price, launch thread) and no line at all when it carries none. The same
    fields and the same links as ``_release_row``; a page of sixty run-on
    lines was hard to scan (the maintainer, 2026-11-15).

    The page's intro says what the score is and that prices are per million
    tokens, so the block prints "AA Index 54" and "$2 in / $10 out" rather
    than repeating the long forms on every line. A price that only repeats
    the kind tag ("open weights") is printed once, as the tag.
    """
    name_html, thread = _release_name_and_thread(e)
    kind = str(e.get("kind") or "").strip()
    note = (e.get("note") or "").strip()
    facts = _release_block_facts(e, kind)
    if thread:
        facts.append(f'<a class="rel-thread" href="{_esc(thread)}"{_ext(thread)}>Launch thread</a>')
    return (
        '<article class="rel">'
        f'<div class="rel-head"><h3 class="rel-title">{name_html}</h3>'
        + (f'<span class="rel-kind">{_esc(kind)}</span>' if kind else "")
        + "</div>"
        + (f'<p class="rel-note">{_esc(note)}</p>' if note else "")
        + (f'<p class="rel-facts">{" ".join(facts)}</p>' if facts else "")
        + "".join(_release_update(u, kind) for u in e.get("updates") or []
                  if isinstance(u, dict))
        + "</article>"
    )


def _release_block_facts(e: dict, kind: str) -> list[str]:
    """A release's (or an update's) score and price as labelled spans, the
    long forms the intro explains shortened. As _release_figures does for the
    one-line layout, a figure that only repeats the kind tag is left out."""
    score = str(e.get("aa_score") or "").strip().replace("AA Intelligence Index", "AA Index")
    cost = release_cost_text(str(e.get("cost") or "").strip()).removesuffix(" per MTok").strip()
    facts = []
    if score and score.lower() != kind.lower():
        facts.append(f'<span class="rel-fact"><span class="rel-label">Score</span> {_esc(score)}</span>')
    if cost and cost.lower() != kind.lower():
        facts.append(f'<span class="rel-fact"><span class="rel-label">Price</span> {_esc(cost)}</span>')
    return facts


def _release_update(u: dict, kind: str) -> str:
    """One update a later edition made to a release, inside its block: the
    date it was made, what changed, the figures it gave (a new kind tag
    shown as a tag) and the page it was read on. The launch-day line above it
    stays as it was."""
    when = u.get("updated_on")
    label = f"Updated {when.day} {when:%b}" if isinstance(when, date) else "Updated"
    listed = str(u.get("listed_on") or "")[:4]
    if isinstance(when, date) and listed.isdigit() and int(listed) != when.year:
        label += f" {when.year}"
    new_kind = str(u.get("kind") or "").strip()
    facts = _release_block_facts(u, new_kind or kind)
    if new_kind and new_kind.lower() != kind.lower():
        facts.insert(0, f'<span class="rel-kind">{_esc(new_kind)}</span>')
    source = _safe_url(u.get("source_url"))
    if source != "#":
        facts.append(f'<a class="rel-thread" href="{_esc(source)}"{_ext(source)}>Source</a>')
    note = str(u.get("note") or "").strip()
    return (
        '<div class="rel-update">'
        f'<span class="rel-label">{_esc(label)}</span>'
        + (f'<p class="rel-note">{_esc(note)}</p>' if note else "")
        + (f'<p class="rel-facts">{" ".join(facts)}</p>' if facts else "")
        + "</div>"
    )


def _render_releases(issue, *, link: bool = False) -> str:
    """The 'Notable AI releases' register for the archive issue page (or '').

    One ``li`` per release (``_release_row``). ``link`` adds "All releases"
    under the list, pointing at the /releases timeline: page chrome, so only
    the two web pages ask for it (``render_issue_body``'s ``releases_link``).
    """
    entries = _issue_releases(issue)
    if not entries:
        return ""
    rows = "".join(f"<li>{_release_row(e)}</li>" for e in entries)
    all_link = (
        f'<p class="rel-all"><a href="{RELEASES_PATH}">All releases →</a></p>' if link else ""
    )
    return (
        '<div class="releases"><h2 class="section-h">Notable AI releases</h2>'
        f'<ul class="rel-list">{rows}</ul>{all_link}</div>'
    )


def _funding_row(e: dict, *, closing: bool = False) -> str:
    """One opportunity as a single line, without its ``li``: the name linked
    to its page, the funder and kind tag, the note, then when it closes
    (nothing for an undated line). A reminder is the short form (no note,
    the weekday in the date), as in the email
    (``digest._funding_line_html``)."""
    parts = [_funding_name(e.get("url"), e["name"])]
    parts += [f'<span class="rel-fig">{_esc(w)}</span>' for w in _funding_who(e)]
    note, when = funding_tail(e, closing=closing)
    row = " · ".join(parts)
    if note:
        row += f' <span class="rel-note">— {_esc(note)}</span>'
    elif when:
        row += " —"
    if when:
        row += f' <span class="fund-when">{_esc(when)}</span>'
    return row


def _render_funding(issue, *, link: bool = False) -> str:
    """The 'Funding and Fellowships' section for the archive issue page (or '').

    First listings, then the closing reminders under their own label
    (``digest.split_funding``). ``link`` adds the way in to /grants under the
    list: page chrome, so only the two web pages ask for it
    (``render_issue_body``'s ``funding_link``).
    """
    new, closing = split_funding(_issue_funding(issue))
    if not new and not closing:
        return ""
    body = ""
    if new:
        body += '<ul class="rel-list">' + "".join(
            f"<li>{_funding_row(e)}</li>" for e in new) + "</ul>"
    if closing:
        body += f'<p class="fund-sub">{_esc(FUNDING_CLOSING_LABEL)}</p>'
        body += '<ul class="rel-list">' + "".join(
            f"<li>{_funding_row(e, closing=True)}</li>" for e in closing) + "</ul>"
    all_link = (
        f'<p class="rel-all"><a href="{FUNDING_PATH}">All open funding and fellowships →</a></p>'
        if link else ""
    )
    return (
        f'<div class="funding"><h2 class="section-h">{_esc(FUNDING_HEADING)}</h2>'
        f"{body}{all_link}</div>"
    )


def _render_vibes(issue) -> str:
    """The 'Claude's Vibes' closing column for the archive issue page (or '')."""
    paras = vibes_html_paragraphs(issue, link_attrs=_NEW_TAB)
    if not paras:
        return ""
    body = "".join(f"<p>{p}</p>" for p in paras)
    return (
        '<div class="vibes"><h2 class="section-h">Claude’s Vibes</h2>'
        f"{body}</div>"
    )


def _render_corrections(issue) -> str:
    """The dated notes of corrections made after the edition was sent (or '').

    The edition's last block on every web surface: "Correction, 12 November
    2026: …", one paragraph each, oldest first. Only the date and the note
    are drawn (``digest.issue_corrections``); the note is our editor's prose
    but may quote the maintainer or a source, so it is escaped like any span.
    """
    notes = issue_corrections(issue)
    if not notes:
        return ""
    rows = "".join(
        f"<p><strong>{_esc(correction_label(c))}</strong> "
        f"{_esc(' '.join(str(c.get('note') or '').split()))}</p>"
        for c in notes
    )
    return f'<div class="corrections">{rows}</div>'


def _render_lighter_side(ls: dict | None) -> str:
    """The LEGACY 'Lighter side' closing note for the archive issue page (or '').

    The section was dropped 2026-08-08 — nothing writes ``Issue.lighter_side``
    anymore; this stays so pre-drop editions keep their note on the archive
    (the ``Issue.intro`` precedent). The stored URL is third-party, so the
    scheme allowlist (``_safe_url``) gates the href exactly like a news item.
    """
    if not isinstance(ls, dict) or not (ls.get("url") or "").strip():
        return ""
    url = _safe_url(ls.get("url"))
    title = _esc(ls.get("title") or "A lighter note")
    head = (
        f'<a class="title" href="{_esc(url)}"{_ext(url)}>{title}</a>'
        if url != "#"
        else f'<span class="title">{title}</span>'
    )
    blurb = f'<p class="blurb">{_esc(ls.get("blurb"))}</p>' if ls.get("blurb") else ""
    # Same "Author, Affiliation via Site" attribution as the email surfaces —
    # built from the snapshot via the shared detached-Item helper.
    src = _fmt_source(_lighter_side_item(ls))
    src_html = f'<div class="src">{_esc(src)}</div>' if src else ""
    return (
        '<div class="lighter"><h2 class="section-h">Lighter side</h2>'
        f"{head}{blurb}{src_html}</div>"
    )


def render_issue_body(
    issue, items, *, releases_link: bool = False, funding_link: bool = False,
) -> str:
    """One edition's *content* — the news list, the release register, funding
    and fellowships, quick takes, check-ins, Claude's Vibes and the lighter
    note — with no page chrome (no heading, pager, or caveat). An edition
    corrected after it was sent ends with its dated correction notes: they are
    content, not chrome (unlike the AI caveat, they belong to this edition
    alone), so every surface that draws the body draws them, and a new surface
    cannot leave them off.

    Shared by the archive's single-issue page and ``GET /api/latest`` (which the
    landing page's "Today's Issue" section injects), so an edition reads the same
    on both surfaces from one renderer. Callers supply their own heading and
    surrounding chrome, and must load ``/static/issue.css`` — the stylesheet this
    markup is written against — alongside their own page styles.

    ``items`` is the ordered, pre-loaded item list (so ``.source`` is safe to
    read).

    ``releases_link`` and ``funding_link`` are the only chrome the body can
    carry: "All releases" under the release register, linking the /releases
    timeline, and "All open funding and fellowships" under the funding lines,
    linking /grants. Only the two web pages pass them (the edition page and
    the home page). Off by default, so the JSON API and the feed stay
    content-only, as they do for the subscribe pitch.
    """
    intro_html = f'<p class="lede">{_esc(issue.intro)}</p>' if issue.intro else ""

    if items:
        rows = []
        for it in items:
            # Inline supplementary links (Item.blurb_spans) render as real
            # anchors — outbound, so they open in a new tab like every link
            # that leaves the site; escaping + the scheme allowlist run inside
            # the shared helper (the check-in span machinery).
            blurb = (
                f'<p class="blurb">{blurb_html(it, link_attrs=_NEW_TAB)}</p>'
                if it.blurb else ""
            )
            # Source only — no relevance score (internal machinery, not
            # reader-facing) — and skipped when the title already names it.
            src = _fmt_source(it)
            src_html = f'<div class="src">{_esc(src)}</div>' if src else ""
            # The editor's recommended-reading flag → a small accent badge (the
            # email shows bold / "[Recommended]"; the archive title is already 600).
            rec = (
                ' <span class="rec-tag">Recommended</span>'
                if getattr(it, "recommended", False) else ""
            )
            url = _safe_url(it.url)
            rows.append(
                f'<li><a class="title" href="{_esc(url)}"{_ext(url)}>{_esc(it.title)}</a>{rec}'
                f"{blurb}{src_html}</li>"
            )
        items_html = f'<ol class="items">{"".join(rows)}</ol>'
    else:
        items_html = '<p class="empty">No sufficiently relevant items in this edition.</p>'

    # Under the news (each when present): the release register, then funding
    # and fellowships (the maintainer's order, 2026-12-11), quick takes, ICYMI
    # and the check-ins; then the closing sections: Claude's column, then the
    # lighter note. The email draws the same order (digest.render_issue_text).
    releases_html = _render_releases(issue, link=releases_link)
    funding_html = _render_funding(issue, link=funding_link)
    qtakes_html = _render_quick_takes(issue)
    icymi_html = _render_icymi(issue)
    checkins_html = _render_checkins(issue)
    vibes_html = _render_vibes(issue)
    lighter_html = _render_lighter_side(issue.lighter_side)

    return (
        f"{intro_html}{items_html}{releases_html}{funding_html}{qtakes_html}{icymi_html}"
        f"{checkins_html}{vibes_html}{lighter_html}{_render_corrections(issue)}"
    )


def _nearby_list(issue, nearby) -> str:
    """The "Around this edition" list: ``nearby`` (newest first, ``issue``
    among them) in the archive index's row markup, a size down (date + subject,
    no item count), this edition unlinked. Empty when there
    is no other edition to list."""
    if not any(n is not issue for n in nearby):
        return ""
    rows = []
    for n in nearby:
        title = _esc(headline(n.subject) or n.run_date.isoformat())
        meta = f'<span class="issue-row-meta">{_fmt_date(n.run_date)}'
        if n is issue:
            rows.append(f'<li class="current"><span class="issue-link">{title}</span>'
                        f"{meta} · this edition</span></li>")
        else:
            rows.append(f'<li><a class="issue-link" href="/archive/{n.id}">{title}</a>{meta}</span></li>')
    return (
        '<nav class="nearby" aria-label="Around this edition">'
        '<div class="month">Around this edition</div>'
        f'<ul class="issues">{"".join(rows)}</ul></nav>'
    )


def render_archive_issue(
    issue, items, *, newer=None, older=None, nearby=(), audio=None, comments: str = "",
    subscribed: bool = False,
) -> str:
    """Body HTML for ``GET /archive/{id}`` — one edition in the site shell.

    The edition itself comes from ``render_issue_body`` (shared with the landing
    page); this adds the archive's own chrome: the date + subject heading, the
    AI caveat, prev/next nav, the "Around this edition" list, and the back
    link, with the subscribe pitch between the caveat and the pager (this is
    the page search and shared links land on). ``newer`` / ``older`` are the
    adjacent issues for the pager;
    ``nearby`` is a run of editions newest first, ``issue`` itself included
    (``archive_routes._NEARBY_EDITIONS`` a side). ``audio`` is the edition's
    podcast episode for ``audio_player``, when it has one to show.
    ``comments`` is the readers' section (``render_comments``), placed right
    under the edition and its caveat.
    """
    subject = _esc(headline(issue.subject) or "AI News digest")
    head = (
        f'<p class="meta">{_fmt_date(issue.run_date)}</p>'
        f"<h1>{subject}</h1>"
    )
    pager = (
        '<div class="pager">'
        f'{_pager_side(newer, direction="← Newer")}'
        f'{_pager_side(older, direction="Older →")}'
        "</div>"
    )
    return (
        f'<div class="card">{head}{audio_player(audio)}'
        f'{render_issue_body(issue, items, releases_link=True, funding_link=True)}</div>'
        f'<div class="caveat">{_esc(AI_CAVEAT)}</div>'
        f"{comments}"
        f"{'' if subscribed else subscribe_pitch()}"
        f"{pager}"
        f"{_nearby_list(issue, nearby)}"
        '<a class="backlink" href="/archive">← All past issues</a>'
    )


# --- Reader comments (ai_news/comments.py) ------------------------------------
#
# One server renderer for the section, used three ways: the public page (no
# viewer), the HTML the page's script swaps in once it has read the email's
# ``#discuss=`` token (``POST /archive/<id>/comments/view``), and the page a
# failed post re-renders with the reader's words still in the box. Every
# reader-written string goes through ``_esc``; nothing is linkified.

COMMENTS_HEADING = "Comments"
COMMENTS_EMPTY = "No comments yet."
COMMENTS_JOIN = (
    "Subscribers can comment from the \u201cRead on the web\u201d link in their "
    "morning email."
)
COMMENTS_NOSCRIPT = "Commenting needs JavaScript switched on."
# The form is small and plain on purpose (the maintainer's call,
# 2026-11-23): two boxes, a button, and
# whose subscription it is in small text under them.
COMMENT_NAME_LABEL = "Your Name"
COMMENT_BODY_LABEL = "Your Comment"
COMMENT_SUBMIT = "Post"
COMMENT_NOT_YOU = "not you?"
COMMENT_HIDDEN_NOTE = "Hidden by the moderator. Only you can see it."
COMMENT_SIGNIN_FAILED = (
    "Your comment wasn\u2019t posted: open the \u201cRead on the web\u201d link "
    "in your morning email, then try again."
)
COMMENT_SPAM_HELD_NOTE = (
    "Held back by the spam check. Only you can see it, and the editor can put it back."
)
# Drawn by the server beside the maintainer's own comments, from
# ``comments.maintainer_author_ids`` at render time: never stored, never
# posted, so no name a reader picks can produce it.
COMMENT_MAINTAINER_LABEL = "Integuide"
# Drawn beside every guest's comment (no author row: ``Comment.author_id`` is
# NULL), with the same "·" no name can contain.
COMMENT_GUEST_MARK = "not a subscriber"
# A guest's comment is held until the spam check says it isn't spam, so the
# page says so after a post (the redirect's ``#comment-held``; CSS shows it).
COMMENT_GUEST_HELD = "Thanks. Your comment will show once it’s been checked."
COMMENT_LINK_FAILED = (
    "That link didn’t open the comment form. Each email’s link works on "
    "its own edition only: use the “Read on the web” link in the "
    "email for this one."
)


def _comment_time(dt) -> str:
    """``23 Nov 2026, 9:14 am`` on the edition calendar's clock."""
    from datetime import timezone as _tz

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_tz.utc)
    local = dt.astimezone(config.EDITORIAL_TZ)
    hour = local.hour % 12 or 12
    return f"{_fmt_date(local.date())}, {hour}:{local.minute:02d} {'am' if local.hour < 12 else 'pm'}"


def _comment_body_html(text: str) -> str:
    """Escaped paragraphs; a single line break stays a line break."""
    paras = [p for p in (text or "").split("\n\n") if p.strip()]
    return "".join(f'<p dir="auto">{_esc(p).replace(chr(10), "<br>")}</p>' for p in paras)


def _auth_fields(viewer) -> str:
    """What a viewer's forms carry: the emailed link's token, or the reader
    cookie's CSRF field (the cookie itself rides in the request)."""
    if viewer is None:
        return ""
    if viewer.token:
        return f'<input type="hidden" name="k" value="{_esc(viewer.token)}">'
    return f'<input type="hidden" name="csrf" value="{_esc(viewer.csrf)}">'


def _comment_li(c, titles: dict, own: bool, action_base: str, auth: str,
                maintainer: bool = False) -> str:
    name = _esc(c.display_name)
    if c.author_id is None:
        name += f' <span class="comment-guest">\u00b7 {_esc(COMMENT_GUEST_MARK)}</span>'
    elif maintainer:
        # The "·" is in the text, not only the styling: no name can contain one,
        # so "Name · Integuide" can't be typed, even where CSS is gone.
        name += f' <span class="comment-label">\u00b7 {_esc(COMMENT_MAINTAINER_LABEL)}</span>'
    when = _comment_time(c.created_at)
    about = titles.get(c.item_id)
    about_html = f' <span class="comment-about">on “{_esc(about)}”</span>' if about else ""
    hidden = (
        f'<p class="comment-hidden">'
        f'{_esc(COMMENT_SPAM_HELD_NOTE if c.spam_verdict == "spam" else COMMENT_HIDDEN_NOTE)}</p>'
        if c.hidden_at else ""
    )
    delete = ""
    if own and auth:
        delete = (
            f'<form class="comment-delete" method="post" '
            f'action="{action_base}/{c.id}/delete" '
            "onsubmit=\"return confirm('Delete your comment?')\">"
            f"{auth}"
            '<button type="submit">Delete</button></form>'
        )
    return (
        f'<li class="comment" id="c-{c.id.hex[:12]}">'
        f'<p class="comment-meta"><b>{name}</b> <span class="comment-when">{_esc(when)}</span>'
        f"{about_html}</p>"
        f"{hidden}"
        f'<div class="comment-body">{_comment_body_html(c.body)}</div>{delete}</li>'
    )


def _comment_form(issue, items, viewer, state: dict, action_base: str) -> str:
    author = viewer.author
    if author is None:
        name_field = (
            f'<input type="text" name="name" placeholder="{_esc(COMMENT_NAME_LABEL)}" '
            f'aria-label="{_esc(COMMENT_NAME_LABEL)}" maxlength="{config.COMMENT_NAME_MAX_CHARS}" '
            f'autocomplete="nickname" required value="{_esc(state.get("name"))}">'
        )
        who = ""
    else:
        name_field = ""  # chosen once, with the first comment (ai_news/comments.py)
        who = f"as <b>{_esc(author.display_name)}</b>, "
    # "not you?" clears the reader cookie and leads to subscribing
    # (comments_routes.comments_signout).
    who += (
        f"via {_esc(viewer.masked_address)} "
        f'(<a class="comment-notyou" href="/comments/signout">{_esc(COMMENT_NOT_YOU)}</a>)'
    )
    return (
        f'<form class="comment-form" method="post" action="{action_base}#comments">'
        f"{_auth_fields(viewer)}"
        f"{name_field}"
        f'<textarea name="body" rows="4" maxlength="{config.COMMENT_MAX_CHARS}" '
        f'placeholder="{_esc(COMMENT_BODY_LABEL)}" aria-label="{_esc(COMMENT_BODY_LABEL)}" required>'
        f'{_esc(state.get("body"))}</textarea>'
        f'<div class="comment-foot"><span class="comment-via">{who}</span>'
        f'<button type="submit">{_esc(COMMENT_SUBMIT)}</button></div></form>'
    )


def _guest_form(state: dict, action_base: str) -> str:
    """The form for a reader with no subscription link: a name and a comment
    (``comments_routes.comments_post_guest``). It says nothing about the
    spam check until a post lands on ``#comment-held``: only the redirect
    after a post that landed carries that fragment, never the form's own
    action, or a refused post's page (which keeps the action's address)
    would show the thanks beside the error."""
    return (
        f'<form class="comment-form" method="post" action="{action_base}/guest#comments">'
        f'<input type="text" name="name" placeholder="{_esc(COMMENT_NAME_LABEL)}" '
        f'aria-label="{_esc(COMMENT_NAME_LABEL)}" maxlength="{config.COMMENT_NAME_MAX_CHARS}" '
        f'autocomplete="nickname" required value="{_esc(state.get("name"))}">'
        f'<textarea name="body" rows="4" maxlength="{config.COMMENT_MAX_CHARS}" '
        f'placeholder="{_esc(COMMENT_BODY_LABEL)}" aria-label="{_esc(COMMENT_BODY_LABEL)}" required>'
        f'{_esc(state.get("body"))}</textarea>'
        f'<div class="comment-foot"><span class="comment-via">{_esc(COMMENTS_JOIN)}</span>'
        f'<button type="submit">{_esc(COMMENT_SUBMIT)}</button></div></form>'
        f'<p class="comment-note comment-held" id="comment-held" role="status">'
        f"{_esc(COMMENT_GUEST_HELD)}</p>"
    )


def render_comments(
    issue, items, comments, *, viewer=None, state: dict | None = None,
    maintainer_ids: frozenset | set = frozenset(),
) -> str:
    """The edition page's Comments section.

    ``comments`` are what ``comments.visible_comments`` returns, oldest first:
    the visible ones, plus the viewer's own hidden ones (marked).
    ``viewer`` is the ``comments.Viewer`` a valid email link resolved to, or
    None for the public page. ``state`` carries a failed post back: its
    ``error`` and the reader's own ``body`` / ``name`` / ``about``, so typed
    words are never lost; ``link_failed`` says a token was sent but didn't
    resolve.
    """
    state = state or {}
    action_base = f"/archive/{issue.id}/comments"
    titles = {it.id: it.title for it in items if it.title}
    own_id = viewer.author.id if viewer is not None and viewer.author is not None else None
    count = f' <span class="comment-count">{len(comments)}</span>' if comments else ""
    parts = [f"<h2>{_esc(COMMENTS_HEADING)}{count}</h2>"]
    if state.get("error"):
        parts.append(f'<p class="comment-error" role="alert">{_esc(state["error"])}</p>')
    if viewer is not None and viewer.can_post:
        parts.append(_comment_form(issue, items, viewer, state, action_base))
    else:
        from ai_news.comments import WHY_NOT

        # Anyone without a subscription link gets the guest form (held for
        # the spam check), with the subscriber's line under it.
        guest = viewer is None and config.guest_comments_open()
        if viewer is not None:
            parts.append(f'<p class="comment-note">{_esc(WHY_NOT[viewer.why_not])}</p>')
        elif state.get("link_failed"):
            parts.append(f'<p class="comment-note">{_esc(COMMENT_LINK_FAILED)}</p>')
        elif state.get("signin_failed"):
            parts.append(f'<p class="comment-note">{_esc(COMMENT_SIGNIN_FAILED)}</p>')
        elif guest:
            pass
        elif config.comments_open():
            parts.append(
                f'<p class="comment-note">{_esc(COMMENTS_JOIN)}</p>'
                f'<noscript><p class="comment-note">{_esc(COMMENTS_NOSCRIPT)}</p></noscript>'
            )
        else:
            parts.append(f'<p class="comment-note">{_esc(WHY_NOT["closed"])}</p>')
        if guest:
            parts.append(_guest_form(state, action_base))  # a refused post's words go back in
        elif state.get("body"):
            # Not posted, and no form to put it back in: keep the words where
            # the reader can copy them.
            parts.append(
                '<textarea class="comment-kept" readonly rows="4" aria-label="Your comment">'
                f'{_esc(state["body"])}</textarea>'
            )
    if comments:
        auth = _auth_fields(viewer)
        parts.append(
            '<ol class="comment-list">'
            + "".join(
                _comment_li(c, titles, own_id is not None and c.author_id == own_id,
                            action_base, auth, c.author_id in maintainer_ids)
                for c in comments
            )
            + "</ol>"
        )
    else:
        parts.append(f'<p class="comment-empty">{_esc(COMMENTS_EMPTY)}</p>')
    return (
        f'<section class="card comments" id="comments" data-nosnippet '
        f'data-view="{action_base}/view">{"".join(parts)}</section>'
    )


# Reads the email link's ``#discuss=<token>``, takes it out of the address
# bar at once (a copied URL is then the plain edition link), and swaps in the
# section rendered for that reader. The token goes only in a POST body. It is
# kept in the tab's ``history.state`` (never sent anywhere, not a cookie or
# storage), so a reload of the same tab keeps the form. It runs on load and
# on ``hashchange``: following the link into a tab that already shows the
# page changes only the fragment, which reloads nothing.
COMMENTS_SCRIPT = r"""<script>
(function () {
  function openForm() {
    var m = location.hash.match(/^#discuss=([0-9a-f]{32}\.[A-Za-z0-9_-]+)(?:&c=([0-9a-f]+))?/);
    var kept = history.state && history.state.discussToken;
    if (!m && !kept) return;
    var token = m ? m[1] : kept;
    var target = m ? (m[2] ? "c-" + m[2] : "comments") : null;
    history.replaceState({discussToken: token}, "",
      location.pathname + location.search + (target ? "#" + target : location.hash));
    var sec = document.getElementById("comments");
    if (!sec || !window.fetch) return;
    var body = new URLSearchParams();
    body.set("k", token);
    fetch(sec.getAttribute("data-view"), {method: "POST", body: body, credentials: "same-origin", cache: "no-store"})
      .then(function (r) { return r.ok ? r.text() : null; })
      .then(function (html) {
        if (!html) return;
          sec.outerHTML = html;
        // A reader with a form is subscribed: the subscribe box is noise now.
        if (document.querySelector("#comments form.comment-form")) {
          var ms = document.getElementById("mini-subscribe");
          if (ms) ms.remove();
        }
        if (!target) return;  // a reload: the browser restores the scroll
        var el = document.getElementById(target) || document.getElementById("comments");
        if (el) el.scrollIntoView();
      })
      .catch(function () {});
  }
  openForm();
  window.addEventListener("hashchange", openForm);
})();
</script>"""
