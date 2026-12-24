"""HTML blog-index adapter — for blogs that publish no RSS/Atom feed.

Some high-value sources (notably **Anthropic**) server-side render their blog
index pages but expose no feed. This adapter fetches a configured index page and
reads the posts straight out of the rendered HTML: for each anchor whose URL
matches a configured pattern it pulls the title (the card's heading, else an
element whose class — or a builder's ``data-*name`` attribute — names it a
title, else the anchor text minus any ``<time>`` — and, for an empty or
call-to-action anchor, its ``aria-label``, else the URL slug
— anthropic.com's list rows are ``<time> + category <span> + title <span>``
with no heading, and flattening the whole anchor shipped "Sep 9, 2026
Alignment An alignment assessment…" as a headline on 2026-09-10; a bare
"Read post →" button borrows the heading of the ``<article>``/``<li>`` card
it closes), an optional
summary (the card's first paragraph), and an optional date (a ``<time>``
element). Best-effort throughout — any network or
parse failure degrades to ``[]`` with a log line, exactly like the RSS adapter,
so one restyled page never breaks a daily run.

It reads only the *served* HTML (no JS execution): it works when the index is
server-rendered (the post links are in the initial HTML) and returns nothing
useful for a pure client-rendered SPA — for those, use the ``web_search``
adapter instead.

Config (``source.config``):

- ``index_url``:   page to fetch (falls back to ``source.url``).
- ``link_pattern``: regex a post URL's path must match, e.g. ``r"^/news/[\\w-]+$"``.
  Tested against the resolved URL's path; a missing pattern keeps every
  first-party link (rarely what you want).
- ``allow_hosts``: optional list of hostnames a post URL may live on (defaults to
  the index page's own host; ``www.`` is ignored on both sides). Lets a hub page
  harvest links that point at another first-party host. (Not the case for
  ``alignment.anthropic.com``, once assumed to be such a hub: it hosts its own
  posts at ``/<year>/<slug>/``, so its seed row needs no ``allow_hosts`` —
  checked 2026-09-04.)
- ``limit``:       max posts to return (default 40).

Like every adapter this is a *pure reader* — no DB writes; the ingest pipeline
owns persistence and the global URL-dedup, so returning the whole current index
each run is safe (only genuinely-new URLs become items).
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import TYPE_CHECKING
from urllib.parse import urljoin, urlparse

from ai_news.sources.base import (
    RawItem,
    SourceAdapter,
    exc_text,
    filter_since,
    get_with_retry,
    source_adapter,
    strip_html,
)
from ai_news.storable import storable

if TYPE_CHECKING:
    from ai_news.models import Source

logger = logging.getLogger(__name__)

# A browser-like UA — several hosts 403 plain bot agents (mirrors the RSS adapter).
_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36 ai_news/0.1 (+https://news.integuide.com)"
)
_FETCH_TIMEOUT = 20.0
_DEFAULT_LIMIT = 40
_MAX_SUMMARY = 400

_ANCHOR_RE = re.compile(r"<a\b([^>]*)>(.*?)</a>", re.S | re.I)
# The value may be unquoted: a minifier drops the quotes when the value has
# no spaces (``<a href=https://institute.deepmind.com/essays/x/>``), which is
# every URL — institute.deepmind.com serves its whole index that way and the
# quoted-only form read zero posts off it (retro 2026-09-18). The lookbehind
# keeps ``data-href=`` (a tracking or prefetch attribute) from being read as
# the link (#663 review).
_HREF_RE = re.compile(r"""(?<![\w-])href\s*=\s*(?:["']([^"']+)["']|([^\s"'>]+))""", re.I)
_HEADING_RE = re.compile(r"<h[1-6][^>]*>(.*?)</h[1-6]>", re.S | re.I)
_HEADING_ATTRS_RE = re.compile(r"<h[1-6]\b([^>]*)>(.*?)</h[1-6]>", re.S | re.I)
# A non-heading element that the page's own CSS classes call a title
# (``class="PublicationList-…__title"``, ``card-title``, ``post__headline``)
# — or that a site builder's data attribute does (Framer emits
# ``data-framer-name="Title"`` on an otherwise class-hashed div; periodic.com's
# cards flattened to "<title> <blurb> Announcement" without it):
# the second-best title provenance after a real heading.
_CLASSED_OPEN_RE = re.compile(r"<(span|div|p)\b([^>]*)>", re.S | re.I)
_CLASS_ATTR_RE = re.compile(
    r"""(?:class|data-[\w-]*name)\s*=\s*["']([^"']*)["']""", re.I
)
_TITLE_CLASS_RE = re.compile(r"(?:^|[\s_-])(?:title|headline)(?:[\s_-]|$)", re.I)
_PARA_RE = re.compile(r"<p\b[^>]*>(.*?)</p>", re.S | re.I)
_TIME_RE = re.compile(r"<time\b([^>]*)>(.*?)</time>", re.S | re.I)
# An empty card anchor that names its post only for screen readers
# (forecastingresearch.org: ``<a href=… aria-label="How Accurate Have AI
# Progress Forecasts Been So Far?"></a>`` over an unlinked card). The
# lookbehind keeps ``data-aria-label=`` out, as with ``_HREF_RE``; the
# backreference closes on the SAME quote, so ``"What's next"`` isn't cut at
# its apostrophe.
_ARIA_LABEL_RE = re.compile(
    r"""(?<![\w-])aria-label\s*=\s*(["'])(.*?)\1""", re.I | re.S
)
_DATETIME_ATTR_RE = re.compile(r"""datetime\s*=\s*["']([^"']+)["']""", re.I)


def _norm_host(host: str) -> str:
    """Lower-case a hostname and drop a leading ``www.`` — sites routinely link
    to themselves on the other variant (``www.goodfire.ai`` → ``goodfire.ai``)."""
    host = host.lower()
    return host[4:] if host.startswith("www.") else host


# Generic call-to-action labels that sometimes serve as a featured card's whole
# anchor text — never a real title.
_CTA_TEXTS = {
    "learn more", "read more", "read article", "read the article", "read post",
    "read the post", "read the latest article", "read story", "read full article",
    "continue reading", "view all", "see more",
}


def _is_cta(text: str) -> bool:
    """A call-to-action label, arrows and ellipses aside ("Read post →" is
    blog.eleuther.ai's only anchor text per card)."""
    return text.lower().strip(" \t→›»↗>….-").strip() in _CTA_TEXTS


# A card container opening tag — scopes the look-back for a CTA anchor's heading.
_CARD_OPEN_RE = re.compile(r"<(?:article|li)\b[^>]*>", re.I)
_CARD_CLOSE_RE = re.compile(r"</(?:article|li)\s*>", re.I)
# "sub-title" / "sub_title" is a subtitle, not the headline: folded to
# "subtitle", which the separator-bounded _TITLE_CLASS_RE doesn't match.
_SUB_TITLE_RE = re.compile(r"\bsub[-_](?=title|headline)", re.I)


def _is_title_classed(attrs: str) -> bool:
    """Whether a heading's attributes name it a title (never a sub-title)."""
    return any(
        _TITLE_CLASS_RE.search(_SUB_TITLE_RE.sub("sub", a.group(1)))
        for a in _CLASS_ATTR_RE.finditer(attrs)
    )


def _card_heading(preamble: str) -> tuple[str, str] | None:
    """``(heading, card markup)`` for the card a CTA-only anchor closes, or None.

    Card grids often put the headline in an ``<h3>`` BESIDE the anchor, not in
    it (``<article><h3>Title</h3><p>…</p><a>Read post →</a></article>`` —
    blog.eleuther.ai's "Latest Posts"). ``preamble`` is the markup between the
    previous anchor and this one; it counts only when it opens a card
    (``<article>`` / ``<li>``), and only the part after the LAST opening, so a
    section header ("Latest Posts") or the previous card's heading is never
    read as this post's title — and not at all once that card has CLOSED
    (``<article><img></article><h2>More from the blog</h2><a>View all →</a>``).
    A title-classed heading wins, else the last non-empty one (an eyebrow
    leads a card, its headline follows).
    """
    opens = list(_CARD_OPEN_RE.finditer(preamble))
    if not opens:
        return None
    card = preamble[opens[-1].end():]
    if _CARD_CLOSE_RE.search(card):
        return None
    headings = [m for m in _HEADING_ATTRS_RE.finditer(card) if strip_html(m.group(2))]
    if not headings:
        return None
    best = next((m for m in headings if _is_title_classed(m.group(1))), headings[-1])
    return best.group(2), card


def _slug_title(path: str) -> str:
    """Fallback title from the URL's last path segment (``/blog/our-series-b`` →
    ``Our series b``) — for image-only or CTA-labelled card anchors."""
    seg = path.rstrip("/").rsplit("/", 1)[-1]
    seg = re.sub(r"[-_]+", " ", seg).strip()
    return seg[:1].upper() + seg[1:] if seg else ""


def _title_classed_element(inner: str) -> str | None:
    """The inner HTML of the first title-classed span/div/p in an anchor, or None.

    Scans OPENING tags (not whole elements) so a title span nested inside an
    untitled wrapper ``<div class="card">…</div>`` is still found, and the
    body runs to the element's OWN close — a same-name child (a screen-reader
    ``<span class="sr-only">`` prefix, a ``<span class="badge">``) is counted
    through, not mistaken for the end.
    """
    for m in _CLASSED_OPEN_RE.finditer(inner):
        # Every class / data-*name attribute on the tag is a candidate: a
        # Framer div carries a hashed ``class`` first and the telling
        # ``data-framer-name`` after it.
        if not any(
            _TITLE_CLASS_RE.search(a.group(1)) for a in _CLASS_ATTR_RE.finditer(m.group(2))
        ):
            continue
        tag = m.group(1)
        depth = 1
        body = inner[m.end():]
        for t in re.finditer(rf"<(/?){tag}\b[^>]*>", body, re.I):
            depth += -1 if t.group(1) else 1
            if depth == 0:
                body = body[:t.start()]
                break
        # Only an element with VISIBLE text can be the headline: Framer names
        # decorative layers freely ("Title Icon", "Title Arrow"), and
        # committing to the first title-named match would return the icon's
        # <svg/>, strip to "", and drop the card to the slug fallback — as a
        # nested child (review of the 2026-09-18 retro) OR as a sibling that
        # precedes the real title (#663 review). Skip it and keep scanning;
        # the scan then also walks the empty element's own children, which
        # are empty too. A <time> is never text (a date-only "Title Date").
        if not strip_html(_TIME_RE.sub("", body)):
            continue
        # A title-named WRAPPER around a title-named child ("title-blurb" >
        # "Title" on a Framer card, "entry-title-wrap" > "entry-title") is
        # the wrapper: descend to the innermost title element WITH text, else
        # the wrapper's own body would ship the blurb as part of the headline.
        return _title_classed_element(body) or body
    return None


def _anchor_heading(inner: str) -> str | None:
    """The inner HTML of an anchor's headline heading, or None.

    A heading the page's classes call a title wins over an earlier one:
    governance.ai's cards open with an ``<h5>`` category eyebrow ("Annual
    Reports") before ``<h3 class="blog-post-title">``, and the first-heading
    rule titled every GovAI post by its category (check-logs 2026-09-25).
    Otherwise the first heading, if it has text (an image-only one falls
    through to the title-classed element, as before).
    """
    headings = list(_HEADING_ATTRS_RE.finditer(inner))
    for m in headings:
        if strip_html(m.group(2)) and _is_title_classed(m.group(1)):
            return m.group(2)
    if headings and strip_html(headings[0].group(2)):
        return headings[0].group(2)
    return None


def _parse_date(time_attrs: str, time_text: str) -> datetime | None:
    """Best-effort date from a ``<time>`` element (``datetime`` attr, then text)."""
    iso = ""
    m = _DATETIME_ATTR_RE.search(time_attrs or "")
    if m:
        iso = m.group(1).strip()
    if iso:
        try:
            dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    text = strip_html(time_text, max_len=None)
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def parse_index(
    content: bytes | str,
    *,
    base_url: str,
    link_pattern: str | None = None,
    allow_hosts: list[str] | None = None,
    source_key: str | None = None,
    limit: int = _DEFAULT_LIMIT,
) -> list[RawItem]:
    """Parse a server-rendered index page into RawItems (pure — no network).

    Public for tests. Dedups by post URL; when the same URL appears under
    several anchors (a featured card whose visible anchor is just a "Read more"
    button, then again in the list with a real heading), the *heading* (or
    title-classed element) title wins regardless of order. Stops accepting new
    URLs at ``limit``.
    """
    if isinstance(content, bytes):
        content = content.decode("utf-8", errors="replace")
    # Here, not only in RawItem: a title upgrade below sets a built item's fields.
    content = storable(content)

    pattern = re.compile(link_pattern) if link_pattern else None
    base_host = urlparse(base_url).netloc
    hosts = {_norm_host(h) for h in (allow_hosts or [])} or {_norm_host(base_host)}

    items: list[RawItem] = []
    by_url: dict[str, int] = {}  # clean_url -> index into items
    # Title provenance per url: 3 = real heading or title-classed element,
    # 2 = anchor text, 1 = a card heading borrowed from beside a CTA/image
    # anchor, 0 = slug fallback. A later anchor for the same post upgrades a
    # lower-quality title (featured cards are often an image/CTA anchor + a
    # separate text anchor).
    quality: dict[str, int] = {}
    prev_end = 0
    for anchor_m in _ANCHOR_RE.finditer(content):
        attrs, inner = anchor_m.groups()
        # The markup since the previous anchor: a CTA-only anchor's card heading.
        preamble = content[prev_end:anchor_m.start()]
        prev_end = anchor_m.end()
        href_m = _HREF_RE.search(attrs)
        if not href_m:
            continue
        abs_url = urljoin(base_url, (href_m.group(1) or href_m.group(2)).strip())
        parsed = urlparse(abs_url)
        if parsed.scheme not in ("http", "https") or _norm_host(parsed.netloc) not in hosts:
            continue
        if pattern and not pattern.search(parsed.path):
            continue
        # Strip a trailing #fragment so the same post under two anchors dedups.
        clean_url = parsed._replace(fragment="").geturl()

        # Title: a real heading, else a title-classed element, else the whole
        # anchor text. An image-only heading (<h2><img/></h2>) falls through
        # rather than shadowing a title span. A <time> is never part of a
        # title, whichever arm produced it — a title-classed WRAPPER
        # ("entry-title-wrap") can hold the date beside the headline, and
        # flattening a whole card would prepend its date/category strapline.
        titled = _anchor_heading(inner)
        if titled is None:
            titled = _title_classed_element(inner)
        title = strip_html(_TIME_RE.sub("", titled if titled is not None else inner), max_len=300)
        body = inner  # where the summary and date are read from
        if not title or _is_cta(title):
            label_m = _ARIA_LABEL_RE.search(attrs)
            label = strip_html(label_m.group(2), max_len=300) if label_m else ""
            if label and not _is_cta(label):
                # An empty or CTA anchor's own aria-label names it like anchor
                # text would (forecastingresearch.org's empty card anchors).
                title, q = label, 2
            elif card := _card_heading(preamble):
                # A "Read post →" button closing a card whose heading sits
                # beside it: the card's heading, ranked BELOW anchor text — the
                # heading beside an image anchor can be a category eyebrow
                # (GovAI's <h5>), so any later anchor with its own text or a
                # wrapped heading still wins (#704 review).
                title = strip_html(_TIME_RE.sub("", card[0]), max_len=300)
                body = card[1]
                q = 1
            else:
                # Image-only card or a "Learn more" button — derive from the slug.
                title = _slug_title(parsed.path)
                q = 0
        else:
            q = 3 if titled is not None else 2
        # Summary: the card's first paragraph that isn't the title itself (a
        # <p class="card-title"> would otherwise ride into the scorer twice)
        # or a bare date line (<p class="item-meta">Jul 13, 2026</p>).
        summary = next(
            (
                text
                for text in (strip_html(pm.group(1), max_len=_MAX_SUMMARY) for pm in _PARA_RE.finditer(body))
                if text and text != title and _parse_date("", text) is None
            ),
            "",
        )
        time_m = _TIME_RE.search(body)
        published_at = _parse_date(*time_m.groups()) if time_m else None

        if clean_url in by_url:
            if title and q > quality[clean_url]:
                it = items[by_url[clean_url]]
                it.title = title
                it.summary = summary or it.summary
                it.published_at = published_at or it.published_at
                quality[clean_url] = q
            continue
        if not title:
            continue  # no readable label and no usable slug — skip
        if len(items) >= limit:
            continue  # cap new posts, but keep scanning for title upgrades

        by_url[clean_url] = len(items)
        quality[clean_url] = q
        items.append(
            RawItem(
                url=clean_url,
                title=title,
                source_key=source_key,
                external_id=clean_url,
                summary=summary or None,
                published_at=published_at,
            )
        )
    return items


@source_adapter
class HTMLAdapter(SourceAdapter):
    type = "html"

    def _index_url(self, source: "Source") -> str | None:
        return (source.config or {}).get("index_url") or source.url

    async def fetch_new(self, source: "Source", since: datetime | None) -> list[RawItem]:
        index_url = self._index_url(source)
        if not index_url:
            logger.warning("HTML source %s has no index url", source.key)
            return []
        cfg = source.config or {}
        try:
            limit = int(cfg.get("limit", _DEFAULT_LIMIT))
        except (TypeError, ValueError):
            limit = _DEFAULT_LIMIT
        try:
            resp = await get_with_retry(
                index_url, timeout=_FETCH_TIMEOUT, user_agent=_USER_AGENT
            )
            content = resp.text  # honor the declared charset, not blind UTF-8
            items = await asyncio.to_thread(
                parse_index,
                content,
                base_url=index_url,
                link_pattern=cfg.get("link_pattern"),
                allow_hosts=cfg.get("allow_hosts"),
                source_key=source.key,
                limit=limit,
            )
            # The shared helper to_utc-normalises both sides — a SQLite round-trip
            # hands the cursor back naive, and our <time> dates are always aware.
            return filter_since(items, since)
        except Exception as exc:  # network / HTTP / parse error — skip this source
            logger.warning("HTML fetch failed for %s (%s): %s", source.key, index_url, exc_text(exc))
            return []
