"""Shared item plumbing for the pipeline stages.

Two jobs: resolving a model-found story (the revise pass's
reviewer-requested addition, or the assembly editor's web-check addition) to a
real ``Item`` row, enforcing the never-an-unsourced-item invariant in code —
not only in the providers' JSON parsing; and the verbatim-quote guarantee for
Quick-Take cards (``ensure_verbatim_quotes``), so a card can never quote a
model-written *description* of a post as if it were the post itself.
"""

from __future__ import annotations

import asyncio
import codecs
import ipaddress
import logging
import re
from urllib.parse import urlparse

import httpx
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from ai_news import webhooks
from ai_news.anomalies import note_anomaly
from ai_news.llm.provider import LLMProvider, ScoreInput, _is_http_url
from ai_news.models import EMPTY_CATEGORIES, Item, ItemStatus, Source, ITEM_AUTHOR_MAX_LEN
from ai_news.pipeline.score import AGED_OUT_REASON
from ai_news.private_note import without_private_note
from ai_news.sources import x as x_source
from ai_news.sources.base import strip_html, strip_tracking_params, through_last_tag
from ai_news.storable import storable

logger = logging.getLogger(__name__)

# Engagement-JSON marker: this item's ``summary`` is the post's own verbatim
# text (X-adapter ingest contract, or fetched here through the official API) —
# the only thing a Quick-Take card may render inside quote marks. Lives in the
# schemaless ``Item.engagement`` JSON (the ``categories`` precedent: additive,
# no migration); the prompt-rendering whitelist ignores unknown keys, so it
# never leaks into a signals line.
VERBATIM_QUOTE_KEY = "x_verbatim"

# Sibling stamp for a Hacker News *link* post: ``summary`` is the destination
# page's own description (its og/meta description, fetched here). An HN link
# post's only adapter-captured text is the submitter-editable HN title —
# quoting that attributes words to a publication that may never have written
# them (the 2026-08-05 review finding) — so quotability hinges on what is
# actually on the other side of the link, captured at repair time.
PAGE_VERBATIM_KEY = "page_verbatim"

# Sibling stamp for a LessWrong/AF *comment* permalink (a Quick Take) that
# arrived via a tip or scout: those rows' summaries are model prose about the
# take, and the page's og tags describe the container post, not the comment —
# so the repair fetches the comment's own body through the same GraphQL API
# the shortform adapter reads. lesswrong_shortform-adapter rows carry the
# take's text by contract and are stamped without a fetch (the X-adapter rule).
LW_VERBATIM_KEY = "lw_verbatim"

# A stamp about the TITLE, in the same JSON: this row's title is the title of
# the X Article its post publishes (``review._store_reply_post``), a real
# headline on a status URL. It has to be recorded, not inferred: such a post's
# own text is usually only a link, so the stored text opens with the Article's
# title, exactly as a post's stored text opens with the words it is titled by
# (``assemble.needs_headline``).
X_ARTICLE_TITLE_KEY = "x_article_title"

# One assembly's flagged pool is small (a handful of tweets); this only bounds
# a pathological day, per repair channel (X statuses and HN pages cap
# independently). Billing is per post returned, like the timeline reads.
_VERBATIM_FETCH_MAX = 20

# Destination-page fetch knobs for the HN repair path (the adapters' values).
# Fetches run concurrently (the ingest gather+semaphore precedent) with a
# single attempt each: this sits on the morning critical path inside
# assembly, and a failed page fetch costs one card, not a source-day —
# sequential 2-attempt fetches could add >10 min before the preview email.
_PAGE_FETCH_TIMEOUT = 20.0
_PAGE_FETCH_CONCURRENCY = 5
_PAGE_FETCH_MAX_REDIRECTS = 5
# One wall-clock bound on a whole fetch: the lookups, every hop, each checked
# address tried and the body read. httpx's timeout is per operation, so a
# name with many dead addresses, or a page trickling its body, would
# otherwise hold a semaphore slot on the morning critical path for minutes.
_PAGE_FETCH_TOTAL_TIMEOUT = 60.0
# The meta tags _page_quote_text scans live in <head>; a submitter-chosen URL
# must not stream an unbounded body on the morning critical path.
_PAGE_FETCH_MAX_BYTES = 512 * 1024
_PAGE_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36 ai_news/0.1 (+https://news.integuide.com)"
)

# Item.url is a bounded VARCHAR — a longer URL would abort the caller's whole
# transaction at flush, and truncating it would store a corrupt link (which the
# never-an-unsourced-item invariant exists to prevent). Same limit as ingest's.
_MAX_URL_LEN = Item.__table__.c.url.type.length
_MAX_SOURCE_LABEL_LEN = Item.__table__.c.source_label.type.length
_MAX_AUTHOR_LEN = ITEM_AUTHOR_MAX_LEN  # Text column; clamp is our own bound


def _fetchable_page_url(url: str) -> bool:
    """The static half of the destination-page fetch's SSRF guard — the first
    pipeline fetch of a fully third-party-chosen URL (an HN submitter's link,
    vs the admin-configured Source urls and the known-redirector shortlink
    hosts). Refuses non-http(s) schemes, ``localhost`` and IP literals that
    aren't public (the callback guard's rule, ``webhooks._is_public``); cheap
    and offline, so callers also use it to pick candidates. The other half is
    ``_PinnedTransport``, at connection time."""
    try:
        parsed = urlparse(url or "")
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if not host or host == "localhost":
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True  # a hostname: resolved and checked by _PinnedTransport
    return webhooks._is_public(ip)


def _page_connection_transport() -> httpx.AsyncBaseTransport:
    """The transport that opens the pinned connections (tests swap it)."""
    return httpx.AsyncHTTPTransport()


class _PinnedTransport(httpx.AsyncBaseTransport):
    """The connection-time half of the page fetch's SSRF guard.

    Every request, each redirect hop included, is checked again statically,
    then its host is resolved and refused unless EVERY address is public
    (``webhooks.resolve_public_all``, the callback guard's own rule, so the
    two fetches of third-party-chosen URLs can't drift apart). The
    connection goes to a checked address itself, never a fresh lookup, so a
    name that maps to loopback or a metadata address (or changes its answer
    between check and connect) can't redirect it; addresses are tried in
    order, the next only when a connect fails. For a name, the name stays in
    the Host header and TLS SNI, so the certificate is still checked against
    it.

    Pinning happens here, below the client, so the client's own request keeps
    the name: cookies are stored and sent by the site's name, httpx's request
    log line and its error text name the site, not an address."""

    def __init__(self) -> None:
        self._inner = _page_connection_transport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if not _fetchable_page_url(str(request.url)):
            raise ValueError("destination URL refused by the fetch guard")
        host = request.url.raw_host.decode("ascii").rstrip(".")
        try:
            addresses = await webhooks.resolve_public_all(host)
        except webhooks.CallbackRefused:
            raise ValueError("destination host refused by the fetch guard") from None
        try:
            ipaddress.ip_address(host)
        except ValueError:
            literal = False
        else:
            literal = True  # nothing to put in SNI; still connect to the checked form
        extensions = dict(request.extensions)
        if not literal:
            extensions["sni_hostname"] = host
        for i, address in enumerate(addresses):
            # request.headers already carries Host: the name (and any port).
            pinned = httpx.Request(
                request.method, request.url.copy_with(host=address),
                headers=request.headers, extensions=extensions,
                stream=request.stream,
            )
            try:
                return await self._inner.handle_async_request(pinned)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if i == len(addresses) - 1:
                    raise
        raise ValueError("destination host does not resolve")  # resolve_public_all never returns []

    async def aclose(self) -> None:
        await self._inner.aclose()


async def _fetch_page_html(url: str) -> str:
    """Bounded single-attempt GET of a submitter-chosen destination page.

    Deliberately NOT the adapters' ``get_with_retry``, for three reasons this
    call site is alone in having:
    - **Every hop goes through the SSRF guard** (``_PinnedTransport``):
      redirects are walked manually, so an ordinary public page that 302s to
      an internal or metadata address is refused at that hop, and each hop's
      host is resolved and pinned. The shared client's
      ``follow_redirects=True`` would follow such a hop unchecked.
    - **The body read is capped** at ``_PAGE_FETCH_MAX_BYTES`` — everything
      ``_page_quote_text`` needs lives in ``<head>``, and an unbounded
      ``resp.text`` on a third-party-chosen URL is a cheap way to hurt the
      morning critical path.
    - **Failures are not anomaly-ledger noted**: an unreadable (paywalled,
      Cloudflare-fronted) destination page is the design's accepted outcome —
      the item stays unquotable — not a pipeline problem to put ahead of a
      real outage in the reviewer's OPERATIONAL NOTES. The caller still logs
      each miss.
    Raises on any failure; single attempt (a failed fetch costs one card).
    """
    return (await _fetch_page(url))[0]


async def _fetch_page(url: str) -> tuple[str, str]:
    """``_fetch_page_html``'s fetch (same guard, cap and timeouts), returning
    ``(html, final_url)``: the URL the redirects ended on, which a caller that
    links the page it read (``pipeline/funding.py``) needs."""
    async with asyncio.timeout(_PAGE_FETCH_TOTAL_TIMEOUT), httpx.AsyncClient(
        transport=_PinnedTransport(),
        timeout=_PAGE_FETCH_TIMEOUT,
        follow_redirects=False,
        # An HTTPS_PROXY would make the pinned connection a CONNECT through
        # the proxy, which resolves the name itself. (A client given its own
        # transport already ignores environment proxies; this keeps it so.)
        trust_env=False,
        # httpx asks for every encoding it has a package for; read_capped reads these.
        headers={"User-Agent": _PAGE_USER_AGENT, "Accept-Encoding": "gzip, deflate"},
    ) as client:
        for _ in range(_PAGE_FETCH_MAX_REDIRECTS + 1):
            async with client.stream("GET", url) as resp:
                if resp.is_redirect:
                    location = resp.headers.get("location")
                    if not location:
                        raise ValueError("redirect without a Location header")
                    url = str(httpx.URL(url).join(location))
                    continue
                resp.raise_for_status()
                body = await webhooks.read_capped(resp, _PAGE_FETCH_MAX_BYTES)
                charset = resp.encoding or "utf-8"
                if codecs.lookup(charset).name == "punycode":
                    # Not a page's charset, and the one decoder in Python whose
                    # time grows with the square of the text's length.
                    charset = "utf-8"
                return storable(body.decode(charset, errors="replace")), url
    raise ValueError("too many redirects")


def has_verbatim_quote(item: Item) -> bool:
    """True when this item carries a verbatim-summary stamp (any kind)."""
    eng = item.engagement or {}
    return bool(eng.get(VERBATIM_QUOTE_KEY) or eng.get(PAGE_VERBATIM_KEY)
                or eng.get(LW_VERBATIM_KEY))


def stamp_item(item: Item, key: str, value: object = True) -> None:
    """Set a provenance stamp in ``Item.engagement``."""
    eng = dict(item.engagement or {})
    eng[key] = value
    item.engagement = eng  # reassign — JSON column mutation isn't change-tracked


def note_x_author(item: Item, ctx: "x_source.StatusContext") -> None:
    """Credit a looked-up X post to its account: the ``@handle`` byline when
    the row has none, and the account's display name (``user.name``, cleaned
    at this door) under ``X_NAME_KEY`` so the attribution line can print
    "Name (@handle)" for an account we don't follow. The name is stored only
    beside the handle it belongs to, never beside a byline the row already
    had; ``digest.x_author_name`` reads it."""
    if not item.author:
        item.author = ctx.author
    name = ctx.display_name
    if name and ctx.author and (item.author or "").lower() == ctx.author.lower():
        stamp_item(item, x_source.X_NAME_KEY, name)


def note_x_media(item: Item, ctx: "x_source.StatusContext") -> None:
    """Record a looked-up post's attached media on its Item (under
    ``x.X_MEDIA_KEY``, through ``x.clean_media``) for ``pipeline.media`` to
    read. A row that already carries media keeps its own entries: they may
    already hold a reading."""
    if not ctx.media or (item.engagement or {}).get(x_source.X_MEDIA_KEY):
        return
    entries = x_source.clean_media(ctx.media)
    if entries:
        stamp_item(item, x_source.X_MEDIA_KEY, entries)


def mark_verbatim_quote(item: Item, key: str = VERBATIM_QUOTE_KEY) -> None:
    stamp_item(item, key)


def is_hn_link_post(item: Item) -> bool:
    """An HN-adapter row (they always carry ``hn_points`` — the #523 gate)
    whose URL points off-site, i.e. at the submitted article rather than the
    HN discussion thread (text posts link the thread and quote their own
    ``story_text``). A malformed URL (item URLs are stored unvalidated by
    design, and ``urlparse`` raises on some shapes) counts as a link post:
    that keeps the row unquotable — the safe direction — since the page
    fetch guard will refuse it too."""
    if (item.engagement or {}).get("hn_points") is None:
        return False
    try:
        host = (urlparse(item.url or "").hostname or "").lower().removeprefix("www.")
    except ValueError:
        return True
    return host not in ("", "news.ycombinator.com")


def is_manifold_swing_item(item: Item) -> bool:
    """A Manifold swing/milestone row the tracker emitted.

    Keyed on provenance the row itself carries — the manifold.markets host
    plus the ``#swing-`` fragment ``tracker._swing_url`` always writes —
    never on ``engagement`` (its ``manifold_*`` keys are nullable API fields:
    a market returning neither volume nor bettors stores ``engagement=None``)
    and never on the possibly-unloaded ``item.source`` relationship
    (MissingGreenlet). ``assemble._quote_text`` keys on this to quote the
    composed market TITLE, never the multi-sentence swing narration in
    ``summary`` — and ``is_verbatim_quotable`` below admits a manifold row
    as a card only when this predicate matches it, so the two decisions
    can't diverge: a manifold-sourced row this misses (malformed URL, or a
    future non-tracker row) is unquotable and the attach guard drops the
    pick rather than shipping the narration as a fake quotation."""
    return is_manifold_swing_url(item.url)


def is_manifold_swing_url(url: str | None) -> bool:
    """A URL ``tracker._swing_url`` wrote: a manifold.markets page with a
    ``#swing-`` fragment. The fragment IS the page here (one per market per
    day), which is why ``assemble.page_keys`` never folds it away."""
    try:
        parts = urlparse(url or "")
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    return (
        (host == "manifold.markets" or host.endswith(".manifold.markets"))
        and parts.fragment.startswith("swing-")
    )


def is_verbatim_quotable(item: Item, source_type: str | None) -> bool:
    """May a Quick-Take card render ``item.summary`` inside quote marks?

    The rule is provenance, not host: quotable summaries are the author's or
    publication's own captured text, never model prose *about* the content.
    - Stamped rows (X-adapter / API-fetched, see ``ensure_verbatim_quotes``)
      are quotable; an unstamped X-status URL is not (its summary may be a
      scout/roundup/tip description — the 2026-08-02 misquote).
    - Non-X: adapter-captured summaries (rss/html, and an HN *text* post's
      ``story_text``) are the publication's or author's own text; a
      ``web_search`` row's summary is the scout model's prose, and a
      sourceless row (tips / editor-added) is ``extract_tips``/assembly
      prose — neither may be quoted. A ``manifold`` swing/milestone row IS
      allowed as a card (2026-08-03 review: "markets should be considered
      Quick Takes"): no third party is being impersonated — the card carries
      the item's own composed market line (``assemble._quote_text`` uses the
      title, not the swing narration), a factual line of our own text —
      gated on ``is_manifold_swing_item`` (the same predicate ``_quote_text``
      keys on) so a manifold-sourced row the predicate misses is *dropped*
      rather than quoting the narration in ``summary`` as a fake quotation
      (a missing card beats a fabricated quote, and the two decisions
      genuinely can't diverge). An HN **link** post holds no captured text at all beyond
      the submitter-editable HN title, so it is quotable only once
      ``ensure_verbatim_quotes`` has fetched the destination page's own
      description (``PAGE_VERBATIM_KEY``). A tipped/scout-found LessWrong
      Quick Take (comment permalink) likewise repairs via the GraphQL
      comment body (``LW_VERBATIM_KEY``). Residual gap, accepted: roundup
      children sit on the newsletter's rss Source row, so their
      model-written story summaries pass this check.

    An adapter row that captured NO summary (``has_own_text``) has only its
    headline, which may be a URL slug: not quotable either (2026-11-19).

    ``source_type`` is passed explicitly (never read off ``item.source``)
    because callers may hold freshly-created rows whose relationship isn't
    loaded — a sync lazy-load under async SQLAlchemy raises MissingGreenlet.
    """
    if has_verbatim_quote(item):
        return True
    if is_hn_link_post(item):
        return False
    if x_source.parse_status_url(item.url or "") is not None:
        return False
    if source_type == "manifold":
        return is_manifold_swing_item(item)
    return source_type is not None and source_type != "web_search" and has_own_text(item)


def has_own_text(item) -> bool:
    """Did we capture any of the row's text beyond its headline?

    A card quotes ``Item.summary``; with none, ``assemble._quote_text`` falls
    back to the title, and a title is not always the publication's words: the
    html adapter titles a text-less index anchor from its URL slug
    (``html._slug_title``; Epoch's /latest page is all such anchors). On
    2026-11-19 a card went out quoting "How good are fable 5 2 and gpt 6 2
    astra at real work" as Epoch AI's words. Such a row has nothing to quote,
    so it is unquotable, like an HN link post before its page is read; it
    stays a normal news candidate.

    The HN adapter's traction line is our string, not captured text, so an HN
    text post with no body (its summary is that line alone) has none either:
    ``_quote_text`` strips the line and would fall back to the title the same
    way (#1022 review)."""
    return bool(strip_hn_traction(item, without_private_note(item.summary).strip()).strip())


# The HN adapter ends every summary with its own traction line ("264 points,
# 276 comments on Hacker News", after " — " when the post has a body): scorer
# context we composed, not the author's words.
_HN_TRACTION_TAIL_RE = re.compile(r"(?:\s*—)?\s*\d+ points, \d+ comments on Hacker News$")


def strip_hn_traction(item, text: str) -> str:
    """``text`` without the HN adapter's trailing traction line.

    ONE strip for the two readers that must agree: ``assemble._quote_text``
    (what a card quotes) and ``has_own_text`` (whether there is anything to
    quote). Gated to rows the HN adapter actually produced (they always carry
    ``engagement.hn_points``), so a tweet ABOUT an HN thread that happens to
    end with the phrase is not truncated by the lexical match."""
    if (item.engagement or {}).get("hn_points") is None:
        return text
    return _HN_TRACTION_TAIL_RE.sub("", text)


_META_TAG_RE = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)
# The name is tried from its first character only: tried again from each later
# one, a tag holding one very long word costs the square of its length.
_META_ATTR_RE = re.compile(r"""(?<![\w:-])([\w:-]+)\s*=\s*("([^"]*)"|'([^']*)')""")
_DESCRIPTION_KEYS = ("og:description", "twitter:description", "description")
_TITLE_KEYS = ("og:title", "twitter:title")


_TITLE_OPEN_RE = re.compile(r"<title\b", re.IGNORECASE)
_TITLE_ELEMENT_RE = re.compile(r"<title\b[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
# " | Site", " · Site", " » Site": the site-name suffix a <title> element
# carries; only the LAST such segment is dropped, and only when what remains
# is a plausible headline (a lone site name must not become one). A spaced
# ASCII hyphen is ambiguous — " - The Verge" is a suffix, " - and everyone
# reacts" is the headline's own clause — so that branch demands a tail SHAPED
# like a site name: one to four Capitalised words (or a bare domain), no
# sentence punctuation. En/em dashes and colons are never separators.
_TITLE_SUFFIX_RE = re.compile(
    r"\s+[|·»]\s+[^|·»]{1,60}$"
    r"|\s-\s(?:[A-Z][\w'&-]*|[\w-]+\.[a-z]{2,})(?:\s+[A-Z][\w'&-]*){0,3}$"
)

# A 200-serving interstitial — a Cloudflare challenge, a "please enable
# JavaScript" shell, a paywall or cookie wall — carries no og:title but does
# carry a <title>, and it is not the article's headline. Storing it would
# clear ``is_url_titled`` and so hide the row from the editors' "supply the
# real headline" path: strictly worse than the URL, which at least reaches an
# editor (#610 review). A genuine headline that happens to mention a captcha
# is the accepted false negative — it fails the same safe direction.
_INTERSTITIAL_TITLE_RE = re.compile(
    r"just a moment|attention required|access (?:denied|to this page has been denied)"
    r"|are you a (?:robot|human)|verify(?:ing)? (?:you are|that you are) (?:human|not a robot)"
    r"|checking your browser|security check|bot (?:verification|detection)|captcha"
    r"|enable javascript|javascript (?:is )?(?:required|disabled)|javascript and cookies"
    r"|\b(?:401|403|404|429|50[0-9])\b|page not found|too many requests|rate limited"
    r"|not available in your (?:region|country)"
    r"|(?:subscribe|sign in|log in|register) to (?:read|continue|view)",
    re.IGNORECASE,
)


def _title_element(html: str) -> str:
    """The ``<title>`` element's text with its trailing site-name segment
    trimmed — the fallback headline when a page carries no og:title; "" for an
    interstitial's title so the row stays URL-titled and reaches an editor."""
    # Only the first <title is tried: when it has no end after it, no later one does.
    first = _TITLE_OPEN_RE.search(html or "")
    m = _TITLE_ELEMENT_RE.match(html, first.start()) if first else None
    if not m:
        return ""
    text = strip_html(m.group(1), max_len=None)
    if _INTERSTITIAL_TITLE_RE.search(text):
        return ""
    trimmed = _TITLE_SUFFIX_RE.sub("", text)
    return (trimmed if len(trimmed) >= 12 else text)[:500]


def _page_quote_text(html: str, *, title_fallback: bool = False) -> tuple[str, str]:
    """(publication's own title, publication's own description) from a page.

    Regex meta-tag scan in the house style (no bs4 — see ``sources/base.
    strip_html``): attribute order varies across sites, so each ``<meta>``
    tag's attributes are parsed into a dict rather than matched positionally.
    Only og/twitter/meta *description* qualifies as quotable text, and the
    title comes from og:title (or twitter:title); the ``<title>`` element
    feeds the description never, and the title only with ``title_fallback``
    (it routinely carries " | Site Name" cruft, which ``_title_element``
    trims — the reply-link reader opts in because its alternative is a
    headline that is a raw URL, 2026-09-06; the HN repair path keeps the
    submitter's title over a guessed one). Either part may come back "" — the
    caller treats no-description as no-repair. Malformed markup (unquoted
    attributes, a literal ``>`` inside a quoted value truncating the tag
    match) degrades the same safe direction: no match → no description.

    Keep its patterns linear in the page's length: it runs inside the event
    loop, where no timeout can stop it.
    """
    found: dict[str, str] = {}
    for tag in _META_TAG_RE.findall(through_last_tag(html or "")):
        attrs = {
            m.group(1).lower(): (m.group(3) if m.group(3) is not None else m.group(4))
            for m in _META_ATTR_RE.finditer(tag)
        }
        key = (attrs.get("property") or attrs.get("name") or "").lower()
        content = strip_html(attrs.get("content"), max_len=None)
        if content and key not in found:  # first occurrence wins per key
            found[key] = content
    title = next((found[k] for k in _TITLE_KEYS if k in found), "")
    if not title and title_fallback:
        title = _title_element(html)
    description = next((found[k] for k in _DESCRIPTION_KEYS if k in found), "")
    # The description becomes Item.summary and rides prompts — clamp it like
    # every adapter summary (strip_html's default) so a pathological page
    # can't store an unbounded one. Cards clamp again at 400 downstream.
    if len(description) > 1200:
        description = description[:1200].rsplit(" ", 1)[0] + "…"
    return title, description


def is_url_titled(item) -> bool:
    """Is this row's headline the placeholder — its own URL, or nothing?

    The reply-link materialiser titles an unreadable page by its URL; that
    marker is what licenses an editor (assembly or revise) to supply a real
    headline for the row, and the only case where a model-written title ever
    replaces a stored one. ``ingest`` titles an adapter row that came back
    titleless by its URL too (``title=ri.title or ri.url``), so such a row is
    equally editor-titleable — deliberately: a URL is never the headline we
    want to print.
    """
    title = (item.title or "").strip()
    return not title or title == (item.url or "").strip()


async def fetch_page_metadata(url: str) -> tuple[str, str]:
    """Best-effort ``(title, description)`` for a third-party page. Never raises.

    The public face of the guarded destination-page fetch (``_fetch_page_html``
    + ``_page_quote_text``) for callers that want a page's own words without
    owning the SSRF/redirect/size hygiene: the reply-link materialiser
    (``review._materialize_reply_article_links``) turning a maintainer's linked
    article into a real candidate row.

    An unreadable page (paywalled, Cloudflare-fronted, timed out) is a normal
    outcome, not a pipeline problem — it degrades to ``("", "")`` and the caller
    falls back to the URL, exactly as the quote-repair path does. A failed fetch
    is logged, never anomaly-noted (the ``_fetch_page_html`` contract); a page
    our own reader fails on is both, as in ``ensure_verbatim_quotes``.
    """
    if not _fetchable_page_url(url):
        return "", ""
    try:
        html = await _fetch_page_html(url)
    except Exception as exc:
        logger.info("Couldn't read page metadata for %s: %s", url, exc)
        return "", ""
    try:
        return _page_quote_text(html, title_fallback=True)
    except Exception:
        # Our own reader's fault, whatever the page holds.
        logger.exception("Reading the page metadata of %s failed", url)
        note_anomaly("revise", "our reader of linked pages failed on a page linked "
                     "in a reply, so the editor got its link without its title or text")
        return "", ""


async def ensure_verbatim_quotes(session: AsyncSession, items: list[Item]) -> set[str]:
    """Make items safe to quote; return the ids of those that never can be.

    An item pointing at an x.com/twitter.com status can arrive through the
    web-search scout, a roundup explosion, or a tip — paths where ``summary``
    is *model-written prose about* the post, not the post itself. A Quick-Take
    card renders ``summary`` inside quote marks, so quoting those items
    fabricates a quote (the 2026-08-02 card that shipped "In a widely shared
    post, X argues that…" as the tweet). This fetches the actual post text
    through the official X API for any unverified X-status item, overwrites
    ``summary`` with it, and stamps ``VERBATIM_QUOTE_KEY``; X-adapter rows
    (whose summaries are the post text by the adapter contract) are stamped
    without a fetch. Best-effort: no token / API failure leaves items
    unstamped. Idempotent — stamped rows are never re-fetched.

    **HN link posts get the same treatment via the destination page**: their
    only captured text is the submitter-editable HN title, so this fetches
    the linked article itself and takes the page's own og/meta description
    as the quotable summary (and its og:title as the honest headline),
    stamping ``PAGE_VERBATIM_KEY``. What's on the other side of the link is
    thereby in front of the editor — a pithy essay dek can carry a card, a
    product page won't — instead of a blanket rule either way. A page that
    can't be fetched (Cloudflare, paywall) or has no description stays
    unquotable; the item remains a normal news candidate either way.

    **LessWrong Quick Takes (comment permalinks) get a third channel**: a
    tipped/scout-found take is a sourceless-or-scout row whose summary is
    model prose, and the page fetch can't help (og tags describe the
    container post, not the comment) — so the repair reads the comment's own
    body through the same GraphQL API the shortform adapter uses, stamping
    ``LW_VERBATIM_KEY``; shortform-adapter rows stamp without a fetch (the
    X-adapter rule).

    The returned set holds every item still failing ``is_verbatim_quotable``
    after the repair pass — unfetchable X posts / LW comments / HN pages plus
    other rows whose summary is model prose (scout/sourceless), which have no
    repair path at all. ``_attach_quick_takes`` refuses to quote them rather
    than misquoting.
    """
    if not items:
        return set()
    src_ids = {it.source_id for it in items if it.source_id is not None}
    type_by_id: dict = {}
    if src_ids:
        type_by_id = dict(
            (await session.execute(
                select(Source.id, Source.type).where(Source.id.in_(src_ids))
            )).all()
        )
    need: list[Item] = []
    for it in items:
        if has_verbatim_quote(it) or x_source.parse_status_url(it.url or "") is None:
            continue
        if type_by_id.get(it.source_id) == "x":
            # X-adapter rows already carry the verbatim post text — stamp,
            # don't refetch.
            mark_verbatim_quote(it)
        else:
            need.append(it)
    if len(need) > _VERBATIM_FETCH_MAX:
        logger.warning(
            "verbatim-quote fetch capped at %d of %d X items — the overflow "
            "stays unquotable this run", _VERBATIM_FETCH_MAX, len(need),
        )
        need = need[:_VERBATIM_FETCH_MAX]
    if need:
        # Self-guarded (no token / API failure → {} or a partial dict); the
        # extra try is the never-abort-the-run belt. include_threads=False:
        # a card quotes ONE post — root + self-thread joined would ship words
        # no single post contains (and bills for the thread reads).
        try:
            contexts = await x_source.fetch_statuses(
                [it.url for it in need],
                max_tweets=_VERBATIM_FETCH_MAX,
                include_threads=False,
            )
        except Exception:
            logger.warning("verbatim-quote fetch failed; items stay unverified",
                           exc_info=True)
            contexts = {}
        for it in need:
            ctx = contexts.get(it.url)
            text = ctx.own_text() if ctx is not None else ""
            if not text:
                logger.warning(
                    "Couldn't fetch verbatim text for X item %s (%s) — "
                    "it stays unquotable", it.id, it.url,
                )
                continue
            it.summary = text
            note_x_author(it, ctx)
            note_x_media(it, ctx)
            mark_verbatim_quote(it)

    # LessWrong Quick Takes (comment permalinks) that arrived via a tip or
    # scout: their summaries are model prose about the take, and the page's
    # og tags describe the container post — fetch the comment's own body
    # through the GraphQL API (the X-repair shape). Adapter rows carry the
    # take's text by contract and stamp without a fetch.
    from ai_news import enrich as _enrich

    lw_need: list[Item] = []
    for it in items:
        if has_verbatim_quote(it) or not _enrich.is_lw_comment_url(it.url or ""):
            continue
        if type_by_id.get(it.source_id) == "lesswrong_shortform":
            mark_verbatim_quote(it, LW_VERBATIM_KEY)
        else:
            lw_need.append(it)
    if len(lw_need) > _VERBATIM_FETCH_MAX:
        logger.warning(
            "verbatim-quote comment fetch capped at %d of %d LW items — the "
            "overflow stays unquotable this run", _VERBATIM_FETCH_MAX, len(lw_need),
        )
        lw_need = lw_need[:_VERBATIM_FETCH_MAX]
    if lw_need:
        texts = await _enrich.fetch_lw_comment_texts([it.url for it in lw_need])
        for it in lw_need:
            found = texts.get(it.url)
            if not found:
                logger.warning(
                    "Couldn't fetch verbatim text for LW comment item %s (%s) "
                    "— it stays unquotable", it.id, it.url,
                )
                continue
            it.summary = found["text"]  # laid out + clamped as the adapter stores it
            if not it.author and found.get("author"):
                it.author = found["author"][:_MAX_AUTHOR_LEN]
            mark_verbatim_quote(it, LW_VERBATIM_KEY)

    # HN link posts: fetch the submitted article and capture ITS words.
    # Excluded on purpose: an HN submission OF a tweet (x.com URL) belongs to
    # the X repair above — on an X-API-down morning the page fetch would
    # otherwise "repair" it with x.com's site boilerplate and stamp it
    # quotable, fabricating a quote in the author's name; and any URL failing
    # the SSRF guard (first pipeline fetch of a submitter-chosen URL).
    hn_need = [it for it in items
               if is_hn_link_post(it) and not has_verbatim_quote(it)
               and x_source.parse_status_url(it.url or "") is None
               and _fetchable_page_url(it.url or "")]
    if len(hn_need) > _VERBATIM_FETCH_MAX:
        logger.warning(
            "verbatim-quote page fetch capped at %d of %d HN items — the "
            "overflow stays unquotable this run", _VERBATIM_FETCH_MAX, len(hn_need),
        )
        hn_need = hn_need[:_VERBATIM_FETCH_MAX]
    if hn_need:
        sem = asyncio.Semaphore(_PAGE_FETCH_CONCURRENCY)

        async def _fetch_one(it: Item) -> tuple[Item, str | None, str | None]:
            async with sem:
                try:
                    html = await _fetch_page_html(it.url)
                except Exception as exc:
                    # Expected outcome for a paywalled/Cloudflare page — the
                    # item stays unquotable. Logged here, deliberately not
                    # anomaly-noted (see _fetch_page_html).
                    logger.warning(
                        "Couldn't read destination page for HN item %s (%s): %s "
                        "— it stays unquotable", it.id, it.url, type(exc).__name__,
                    )
                    return it, None, None
                try:
                    return (it, *_page_quote_text(html))
                except Exception:
                    # Our own reader's fault, whatever the page holds.
                    logger.exception("Reading the page of HN item %s failed", it.id)
                    note_anomaly("quick-takes", "our reader of linked pages failed "
                                 "on a page, so that post can't be a Quick Take")
                    return it, None, None

        for it, page_title, description in await asyncio.gather(
            *(_fetch_one(it) for it in hn_need)
        ):
            if page_title is None:
                continue  # fetch failure, warned in _fetch_one
            if description and description.casefold() in (
                page_title.casefold(), (it.title or "").casefold()
            ):
                # A "description" that merely restates a headline is site
                # chrome, not a dek — nothing worth quote marks.
                description = ""
            if not description:
                logger.warning(
                    "No quotable description on the destination page for HN "
                    "item %s (%s) — it stays unquotable", it.id, it.url,
                )
                continue
            it.summary = description
            if page_title and it.issue_id is None:
                # The publication's own headline replaces the submitter-
                # editable HN title — for pool candidates only. An item
                # already attached to an issue keeps the headline the
                # reviewer saw in the preview (a revise-time quote of a
                # current news item must not rewrite it under them).
                it.title = page_title[:2000]
            mark_verbatim_quote(it, PAGE_VERBATIM_KEY)
    await session.flush()
    return {
        str(it.id) for it in items
        if not is_verbatim_quotable(it, type_by_id.get(it.source_id))
    }


async def get_or_create_item(
    session: AsyncSession,
    *,
    url: str | None,
    title: str | None,
    summary: str | None,
    source_name: str | None,
    provider: LLMProvider,
    score: bool = True,
    status: str = ItemStatus.SCORED,
    source_id=None,
    author: str | None = None,
) -> Item | None:
    """Resolve a model-found (id-less) story to an Item row.

    Reuses an existing row if the URL is already known; otherwise inserts it.
    Either way, with ``score`` a row that was never scored is scored so the
    trends contract (categories) and the displayed relevance stay populated.
    Returns None for anything without a real http(s) URL — we never include an
    unsourced item. :func:`get_or_create` is the same call that also says
    whether the row was created here.

    ``score=False`` skips the per-item scoring call — for a caller creating
    several items in one pass (the tips step) that makes ONE combined
    ``score_items`` call afterwards instead, so the pass costs one LLM
    round-trip rather than one per item.

    ``status``/``source_id``/``author`` apply on CREATE only (an existing row
    keeps its own): the roundup-explosion step births its extracted stories
    ``NEW`` (the generic scorer judges them like any ingested item) and
    attributed to the newsletter's Source row, with ``source_name`` still the
    linked page's publication (→ ``source_label``, the scout precedent).
    """
    item, _created = await get_or_create(
        session, url=url, title=title, summary=summary, source_name=source_name,
        provider=provider, score=score, status=status, source_id=source_id,
        author=author,
    )
    return item


def _never_scored(item: Item) -> bool:
    """No scorer has judged this row: still NULL, or the age-out's stamp
    (``score.AGED_OUT_REASON``: score 0, "never scored")."""
    return item.relevance_score is None or item.relevance_reason == AGED_OUT_REASON


async def get_or_create(
    session: AsyncSession,
    *,
    url: str | None,
    title: str | None,
    summary: str | None,
    source_name: str | None,
    provider: LLMProvider,
    score: bool = True,
    status: str = ItemStatus.SCORED,
    source_id=None,
    author: str | None = None,
) -> tuple[Item | None, bool]:
    """:func:`get_or_create_item`, returning ``(item, created)``.

    ``created`` is True only for a row this call inserted — never for one it
    found by URL or lost a ``uq_items_url`` race to. A caller that treats the
    two differently (the roundup step: a child vs. a corroboration) must read
    it from here rather than from a lookup of its own, which can disagree with
    this one (2026-11-07 audit, ITEM-4: the roundup step looked URLs up
    unstripped, so a utm-tagged link to a row we held missed its lookup, came
    back from here as the existing row, and was stamped and counted as a new
    child).
    """
    if not _is_http_url(url) or len(url) > _MAX_URL_LEN:
        logger.info("Skipping model-added item with no usable source URL: %.120r", url)
        return None, False
    # The ingest path's normalisation, at the other door: a tipped, replied,
    # roundup-extracted or editor-found link sheds its utm_/click-id tags so
    # it dedups against the feed's copy and ships clean.
    url = strip_tracking_params(url)
    item = (
        await session.execute(select(Item).where(Item.url == url))
    ).scalars().first()
    created = False
    if item is None:
        # source_id defaults to None (a model-found story has no Source row) —
        # only the roundup step passes one, tying a child to its newsletter's
        # row. Either way the publication the model named is preserved as
        # source_label so digest._fmt_source credits it instead of "web".
        fresh = Item(
            url=url,
            title=(title or url)[:2000],
            summary=summary or "",
            status=status,
            categories=dict(EMPTY_CATEGORIES),
            source_id=source_id,
            source_label=(source_name or "").strip()[:_MAX_SOURCE_LABEL_LEN] or None,
            author=(author or "").strip()[:_MAX_AUTHOR_LEN] or None,
        )
        # Insert inside a SAVEPOINT so a uq_items_url race rolls back ONLY this
        # failed insert. A bare session.rollback() would unwind the caller's
        # whole in-flight transaction (revised subject + earlier items'
        # assignments). Mirrors the begin_nested() race guard in
        # server/routes.subscribe and the manifold step in pipeline/run.py.
        try:
            async with session.begin_nested():
                session.add(fresh)
                await session.flush()
            item, created = fresh, True
        except IntegrityError:  # raced on uq_items_url — reuse the existing row
            item = (
                await session.execute(select(Item).where(Item.url == url))
            ).scalars().first()
            if item is None:
                return None, False

    # A row found by URL is scored too when no scorer ever judged it (a NEW
    # row whose scoring group failed, or one aged out unscored): every caller
    # that scores here places the row next, and a placed row ships its
    # categories and relevance (2026-11-07 audit, ITEM-6 — it used to ship
    # unscored). Its status is the caller's to set, so it is left alone: a
    # NEW row that ends up unplaced is simply re-scored by the next pass.
    if score and _never_scored(item):
        try:
            # use_batch=False: every caller here is on a critical path — the
            # assembly editor's own additions, and a reviewer-added item during
            # finalize (which holds the finalize flock while it runs). A batch
            # queue tail on a single item would stall the send.
            scored = await provider.score_items(
                [ScoreInput(
                    str(item.id), item.title, item.url, item.summary or "",
                    # Never item.source: a row created in this session has
                    # it unloaded, and a lazy load raises MissingGreenlet.
                    item.source_label or source_name or "web",
                    engagement=item.engagement,
                )],
                use_batch=False,
            )
            if scored:
                item.relevance_score = scored[0].relevance_score
                item.relevance_reason = scored[0].relevance_reason
                item.categories = scored[0].categories
        except Exception as exc:  # scoring is best-effort for a model-added item
            logger.warning("Couldn't score model-added item %s: %s", url, exc)
    return item, created
