"""Source-adapter contract + registry.

An adapter is a pure reader: given a configured ``Source`` and a ``since``
timestamp, it returns the ``RawItem`` list of everything new. Adapters do **no**
database writes — the ingest pipeline owns persistence, cursors, and dedup. That
keeps adapters trivially unit-testable (feed bytes in → items out).
"""

from __future__ import annotations

import asyncio
import contextvars
import html
import logging
import re
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Awaitable, Callable, TypeVar
from urllib.parse import urljoin, urlparse

import httpx

from ai_news import config
from ai_news.storable import storable

if TYPE_CHECKING:  # avoid import cycle at runtime
    from ai_news.models import Source

logger = logging.getLogger(__name__)


T = TypeVar("T")


async def retry_transient(
    attempt: Callable[[], Awaitable[T]],
    *,
    attempts: int = 2,
    retry_wait: float = 2.0,
    on_terminal: Callable[[Exception], None] | None = None,
) -> T:
    """Run ``attempt`` with one (configurable) retry on transient failures.

    The ONE retry policy every HTTP caller in the pipeline shares —
    ``get_with_retry`` (RSS/html/HN/Manifold, a fresh unauthenticated client per
    call), the X adapter's authed-client mirror, and the LessWrong GraphQL POST
    — so the classification lives in exactly one place. ``attempt`` performs
    one request (its own ``raise_for_status`` + any payload validation) and
    returns the result; this helper only decides whether a failure earns a
    second try:

    - an ``httpx.HTTPStatusError`` with a definitive 4xx (404 gone, 403
      bot-blocked, 401 bad token, …) raises immediately — it won't change in
      two seconds, and a permanently-broken source shouldn't tax every run;
    - everything else (connect/TLS/read errors, 5xx, and the two retryable
      4xx — 408 timeout, 429 rate-limit — plus a caller's own ``ValueError``
      on a malformed-but-200 answer) is retried once after ``retry_wait``.

    ``on_terminal`` is called with the exception that is about to propagate
    (the definitive 4xx, or the last failure once attempts are exhausted) —
    the hook the callers use to file the anomaly note.
    """
    last_exc: Exception | None = None
    for i in range(max(1, attempts)):
        if i:
            await asyncio.sleep(retry_wait)
        try:
            return await attempt()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if 400 <= status < 500 and status not in (408, 429):
                if on_terminal is not None:
                    on_terminal(exc)
                raise  # definitive client error — retrying won't help
            last_exc = exc
        except Exception as exc:  # connect/TLS/read — retryable once
            last_exc = exc
    assert last_exc is not None
    if on_terminal is not None:
        on_terminal(last_exc)
    raise last_exc


async def get_with_retry(
    url: str,
    *,
    timeout: float,
    user_agent: str,
    params: dict | None = None,
    attempts: int = 2,
    retry_wait: float = 2.0,
    note_failures: bool = True,
) -> httpx.Response:
    """GET ``url`` with one (configurable) retry on transient failures.

    A daily-cadence poller that fetches each source exactly once per run loses a
    whole source-day to a single transient reset (observed live: Anthropic News
    refused one connection while its sibling pages fetched fine seconds later).
    One short-spaced retry covers that class — see :func:`retry_transient` for
    the classification. A genuinely-down source still degrades to [] in the
    adapter as before, and a terminal failure lands in the anomaly ledger
    (host only) so it shows in the day's OPERATIONAL NOTES. ``params`` is the
    optional query dict (the Manifold client's ``/search-markets`` filters).
    ``note_failures=False`` leaves the anomaly note to the caller — the Manifold
    client notes outages but not a single market's daily 404.
    """

    async def _attempt() -> httpx.Response:
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": user_agent},
        ) as client:
            try:
                # Two arms on purpose: httpx treats params=None the same as no
                # params, but the adapter tests' minimal fake clients take a
                # bare url — keep the no-params call shape they expect.
                resp = await (
                    client.get(url, params=params) if params is not None else client.get(url)
                )
                resp.raise_for_status()
                return resp
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 403 or not config.BROWSER_TLS_FALLBACK:
                    raise
                alt = await _browser_tls_get(url, timeout=timeout, params=params)
                if alt is None or alt.is_error:
                    if alt is not None:
                        logger.info("%s: 403 to httpx, %s over browser TLS too",
                                    urlparse(url).hostname, alt.status_code)
                    raise  # still walled: the 403 stays the terminal failure
                logger.info("%s: 403 to httpx, fetched over browser TLS", urlparse(url).hostname)
                return alt

    return await retry_transient(
        _attempt,
        attempts=attempts,
        retry_wait=retry_wait,
        on_terminal=(lambda exc: _note_fetch_failure(url, exc)) if note_failures
        else (lambda exc: None),
    )


# The bot walls in front of raw *.substack.com feeds (Cloudflare), WordPress.com
# (jack-clark.net, since 2026-10-06) and ai21 403 httpx on its TLS handshake
# whatever the headers say, and pass a client that handshakes like Chrome — so
# a 403 gets one retry through curl_cffi impersonating Chrome. The UA stays an
# honest bot UA: WordPress.com challenged the adapters' stale "Chrome/124" UA
# even over Chrome's handshake, and passed this one (probed 2026-10-12, locally
# and from the prod droplet).
_BROWSER_TLS_UA = "ai_news/0.1 (+https://news.integuide.com)"
# curl has already decoded the body; left in, these would make httpx decode it again.
_DECODED_BODY_HEADERS = {"content-encoding", "content-length", "transfer-encoding"}


async def _browser_tls_get(
    url: str, *, timeout: float, params: dict | None = None
) -> httpx.Response | None:
    """GET ``url`` over Chrome's TLS handshake (curl_cffi), as an
    ``httpx.Response`` so callers can't tell the difference. ``None`` when the
    request itself fails — the caller's original 403 then stands."""
    try:
        from curl_cffi.requests import AsyncSession
    except ImportError:  # a box that skipped `pip install -r requirements.txt`
        logger.warning("curl_cffi is not installed: no browser-TLS retry for %s",
                       urlparse(url).hostname)
        return None
    try:
        async with AsyncSession(impersonate="chrome", timeout=timeout) as session:
            r = await session.get(
                url, params=params, headers={"User-Agent": _BROWSER_TLS_UA},
                allow_redirects=True,
            )
    except Exception as exc:  # curl_cffi's own error tree; any failure = no retry
        logger.info("browser-TLS retry of %s failed: %s", urlparse(url).hostname, exc)
        return None
    headers = [
        (k, v) for k, v in r.headers.multi_items() if k.lower() not in _DECODED_BODY_HEADERS
    ]
    return httpx.Response(
        r.status_code, headers=headers, content=r.content,
        request=httpx.Request("GET", str(r.url)),
    )


def exc_text(exc: BaseException) -> str:
    """An exception for a fetch- or lookup-failed WARNING: its message, or its
    type when the message is empty — httpx's timeouts and connect errors often
    carry none, and "RSS fetch failed for msresearch (…): " with nothing after
    the colon was the whole journald record of a failed poll (check-logs
    2026-10-30). The adapters' fetch warnings, the X lookups, the web_search
    scout and shortlink resolution all log through it."""
    return str(exc) or type(exc).__name__


def _note_fetch_failure(url: str, exc: Exception, *, method: str = "GET") -> None:
    """Record a terminal fetch failure in the anomaly ledger (host only — the
    ledger renders unfenced, so no third-party path/query bytes), so a dead
    source shows in the day's OPERATIONAL NOTES instead of only in journald.
    The adapter still degrades to ``[]`` exactly as before. ``method`` keeps
    the note honest for POST callers (the LW shortform GraphQL adapter)."""
    from ai_news.anomalies import note_anomaly

    host = urlparse(url).hostname or "?"
    if isinstance(exc, httpx.HTTPStatusError):
        desc = f"HTTP {exc.response.status_code}"
    else:
        desc = type(exc).__name__
    note_anomaly("fetch", f"{method} {host} failed: {desc}")


@dataclass
class RawItem:
    """One freshly-read item from a source, before scoring/persistence."""

    url: str
    title: str
    source_key: str | None = None
    external_id: str | None = None
    author: str | None = None
    # A more specific publisher than the Source row — set by the web-search
    # adapter to the individual lab/publication the model attributes a result to
    # (a grouped scout otherwise tars every item with the scout's name). Carried
    # through to Item.source_label; other adapters leave it None.
    source_label: str | None = None
    summary: str | None = None
    published_at: datetime | None = None
    # Optional source-specific subtype. The X adapter tags each post with
    # "original" / "reply" / "quote" / "retweet" so ingest can record per-type
    # cost stats; other adapters leave it None.
    kind: str | None = None
    # Optional reception/traction signals the source natively exposes
    # (numbers only — e.g. {"hn_points": 542} from Hacker News,
    # {"x_likes": 1200} from X's public_metrics). Persisted to
    # ``Item.engagement`` and fed — whitelisted — into the scoring/assembly
    # prompts as importance evidence. None = no signals.
    engagement: dict | None = None
    # X only: the post's attached photos, videos and GIFs (``x.post_media``
    # entries). Ingest stores them under ``Item.engagement["x_media"]``, where
    # ``pipeline.media`` reads each image. None for every other adapter.
    media: list[dict] | None = None
    raw: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("url", "title", "external_id", "author", "source_label", "summary"):
            value = getattr(self, name)
            if isinstance(value, str):
                setattr(self, name, storable(value))
        self.url = (self.url or "").strip()
        self.title = (self.title or "").strip()


class SourceAdapter(ABC):
    """Reads 'what's new since last run' for one kind of source."""

    #: The SourceType string this adapter handles (e.g. "rss").
    type: str

    @abstractmethod
    async def fetch_new(self, source: "Source", since: datetime | None) -> list[RawItem]:
        """Return items newer than ``since`` (or a first-run window if None).

        ``ingest`` never passes None: a source with no cursor yet is read from
        now - ``FIRST_RUN_LOOKBACK_DAYS``. An adapter that needs to know it is
        that first read asks ``is_first_read()``."""
        raise NotImplementedError


# Whether the adapter call in progress is a source's FIRST read (it has no
# cursor yet), which ``since`` cannot say: ingest hands a first read a real
# lookback instant. A contextvar, so it is per task (ingest reads its sources
# concurrently) and no adapter's signature changes for the one that asks.
_first_read: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "ai_news_source_first_read", default=False
)


@contextmanager
def first_read_scope(first: bool):
    """Mark the adapter call inside the block as a first read (or not)."""
    token = _first_read.set(bool(first))
    try:
        yield
    finally:
        _first_read.reset(token)


def is_first_read() -> bool:
    """True while ingest is reading a source that has no cursor yet."""
    return _first_read.get()


# --- Registry ---------------------------------------------------------------

_REGISTRY: dict[str, SourceAdapter] = {}


def register_adapter(adapter: SourceAdapter) -> SourceAdapter:
    """Register an adapter instance under its ``type``."""
    if not getattr(adapter, "type", None):
        raise ValueError("Adapter must define a non-empty `type`")
    _REGISTRY[str(adapter.type)] = adapter
    return adapter


def source_adapter(cls: type[SourceAdapter]) -> type[SourceAdapter]:
    """Class decorator: instantiate and register an adapter."""
    register_adapter(cls())
    return cls


def get_adapter(type_: str) -> SourceAdapter:
    if type_ not in _REGISTRY:
        raise KeyError(f"No source adapter registered for type {type_!r}")
    return _REGISTRY[type_]


def has_adapter(type_: str) -> bool:
    return type_ in _REGISTRY


def registered_types() -> list[str]:
    return sorted(_REGISTRY)


# --- Shared helpers for adapters --------------------------------------------

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def to_utc(dt: datetime | None) -> datetime | None:
    """Normalise a datetime to UTC (a naive input is assumed to already be UTC).

    Adapters compare a feed/tweet ``published_at`` (always tz-aware) against a
    ``since`` cursor that a SQLite round-trip hands back NAIVE — a direct compare
    raises "can't compare offset-naive and offset-aware datetimes" and crashes the
    adapter to ``[]``. Callers also ``strftime('…Z')`` the result (X's start_time),
    so we must truly *convert* an aware non-UTC datetime, not just stamp it — hence
    ``astimezone`` for aware inputs rather than a no-op. Postgres (prod) hands back
    aware-UTC, so that branch is a same-instant round-trip; the point is that every
    adapter's since-handling is robust for any offset.
    """
    if dt is None:
        return None
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def through_last_tag(text: str) -> str:
    """``text`` up to its last ``>``: all of it that can hold a whole tag.

    A pattern like ``<[^>]+>`` reads to the end of the text from every ``<``
    that nothing closes, so a page of open tags costs the square of its
    length. Searched in this part alone, each ``<`` finds its ``>``."""
    return text[: text.rfind(">") + 1]


# A character written as a number this long is no character.
_HUGE_CHARREF_RE = re.compile(r"&#[0-9]{4000,};?")


def unescape(text: str) -> str:
    """``html.unescape``, for text from outside: that one raises ``ValueError``
    on a number past Python's 4,300-digit limit."""
    return html.unescape(_HUGE_CHARREF_RE.sub("\ufffd", text))


def strip_html(text: str | None, *, max_len: int | None = 1200) -> str:
    """Crude HTML→text for feed summaries (no bs4 dependency).

    Tolerates a non-string (a malformed feed/API field handing us a number,
    list, etc.) by treating it as empty — the regex sub would otherwise raise
    ``TypeError`` and crash the calling adapter."""
    if not isinstance(text, str) or not text:
        return ""
    tags = through_last_tag(text)
    text = _TAG_RE.sub(" ", tags) + text[len(tags):]
    text = unescape(text)
    text = _WS_RE.sub(" ", text).strip()
    if max_len and len(text) > max_len:
        text = text[:max_len].rsplit(" ", 1)[0] + "…"
    return text


# --- Shortlink / redirect-wrapper resolution ---------------------------------

# Hosts that are pure redirectors: tweet link-wrappers (t.co) and the common
# newsletter/social shorteners. A link on one of these says nothing about its
# story — and the LLM-side web_fetch tool can't follow t.co at all — so callers
# resolve them server-side to the destination URL before an LLM (or a reader)
# ever sees them. Deliberately a small, known set: resolution issues real GET
# requests, so only hosts that are certainly redirectors belong here.
SHORTLINK_HOSTS = {
    "t.co", "bit.ly", "buff.ly", "ow.ly", "tinyurl.com", "is.gd", "t.ly",
    "dlvr.it", "trib.al", "lnkd.in", "goo.gl", "rb.gy", "shorturl.at",
}

_SHORTLINK_MAX_HOPS = 5  # bounds a shortener→shortener chain
_SHORTLINK_TIMEOUT = 10.0


def is_shortlink(url: str) -> bool:
    """True when ``url``'s host is a known redirect-wrapper (SHORTLINK_HOSTS)."""
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return host.removeprefix("www.") in SHORTLINK_HOSTS


# Query keys that only ever identify the click, never the page: analytics
# campaign tags and ad-click ids. Stripped from every URL at the moment it
# enters the system (ingest, ``get_or_create_item``, a reviewer's reply) so
# the stored — and therefore the linked — URL is the article's own. Matched
# case-insensitively on the key; ``utm_`` is a prefix (utm_source/_medium/
# _campaign/_term/_content/_id and vendor extensions), the rest exact.
# Functional query params (``?v=`` on YouTube, ``?id=`` on arXiv-style
# sites, a Substack ``?r=``) are deliberately NOT here: a false positive
# breaks the link, a false negative merely leaks a tag.
TRACKING_PARAM_PREFIXES = ("utm_",)
TRACKING_PARAMS = {
    "fbclid", "gclid", "gclsrc", "dclid", "gbraid", "wbraid",  # Meta / Google ads
    "msclkid", "twclid", "ttclid", "li_fat_id", "yclid",       # MS / X / TikTok / LinkedIn / Yandex
    "igshid", "igsh",                                          # Instagram share
    "mc_cid", "mc_eid",                                        # Mailchimp
    "_hsenc", "_hsmi", "hsctatracking",                        # HubSpot
    "mkt_tok",                                                 # Marketo
    "vero_id", "oly_anon_id", "oly_enc_id",                    # Vero / Omeda
    "s_kwcid", "ncid", "sr_share", "taid",                     # Adobe / NBC / ShareThis / trueAnthem
    "ss_source", "ss_campaign_id", "ss_campaign_name", "ss_campaign_sent_date",  # Squarespace
    "_ga", "_gl",                                              # GA cross-domain linker
}
# x.com share links append ``?s=20&t=<token>``: the ``s`` is the share
# surface, the ``t`` a per-share token — both junk, but too generic to strip
# off every host.
_HOST_TRACKING_PARAMS = {
    "x.com": {"s", "t"}, "twitter.com": {"s", "t"},
}

# An X post's own page, in every spelling that reaches us: x.com or
# twitter.com, with or without ``www.`` / ``mobile.``, ``/<handle>/status/<id>``
# (and whatever follows the id: ``/photo/1``), or the handle-less share form
# ``/i/web/status/<id>``. The host is matched whole from the scheme, so a
# host that merely ends in "x.com" (netflix.com, wix.com) is never one.
_STATUS_URL_RE = re.compile(
    r"https?://(?:www\.|mobile\.)?(?:x\.com|twitter\.com)/"
    r"([A-Za-z0-9_]{1,20})/status(?:es)?/(\d+)",
    re.IGNORECASE,
)
_STATUS_SHARE_URL_RE = re.compile(  # "x.com/i/web/status/123" share links — no handle
    r"https?://(?:www\.|mobile\.)?(?:x\.com|twitter\.com)/i/(?:web/)?status(?:es)?/(\d+)",
    re.IGNORECASE,
)
# First path segments that are routes, not handles ("x.com/i/status/…").
_NON_HANDLE_SEGMENTS = {"i", "intent", "share", "search", "hashtag", "home"}


def parse_status_url(url: str) -> tuple[str | None, str] | None:
    """Extract ``(handle, tweet_id)`` from an x.com/twitter.com status URL.

    ``handle`` is None for share-style links ("x.com/i/web/status/123") that
    carry no username. Returns None for anything that isn't a status URL
    (profiles, searches, other sites).

    The ONE answer to "is this an X post's page?": the X adapter's lookups,
    the card dedup and ``strip_tracking_params`` all ask it (``sources.x``
    re-exports it; it lives here because that module imports this one).
    """
    url = (url or "").strip()
    m = _STATUS_URL_RE.match(url)
    if m:
        handle, tweet_id = m.group(1), m.group(2)
        if handle.lower() in _NON_HANDLE_SEGMENTS:
            handle = None
        return handle, tweet_id
    m = _STATUS_SHARE_URL_RE.match(url)
    if m:
        return None, m.group(1)
    return None


def _is_x_post_page(parsed) -> bool:
    """``parse_status_url`` for an already-parsed URL, asked of its host and
    path alone, so a port, userinfo or an upper-case host does not hide a
    post page. A URL with no host is not one."""
    host = (parsed.hostname or "").lower()
    return bool(host) and parse_status_url(f"https://{host}{parsed.path}") is not None


def strip_tracking_params(url: str) -> str:
    """``url`` with its tracking query parameters removed; otherwise unchanged.

    Byte-identical output for a URL carrying no tracker — the global URL
    dedup compares stored strings, so a normaliser that re-encoded every
    query would fork the history at the moment it landed. Only the offending
    ``key=value`` segments are dropped; the rest of the query keeps its exact
    bytes and order, the fragment survives (Manifold's ``#swing-`` URLs key
    on it), and a query emptied entirely loses its ``?``. Anything unparsable
    is returned as-is. One exception to "only the offending segments": an X
    post's own page (whatever ``parse_status_url`` reads as one) loses its
    WHOLE query, since no post page needs one: links shared from the X app
    began carrying ``?a=<token>`` in late October 2026, which no key list
    knew, and nine were published. The next share parameter is covered too.

    Also drops a backslash artifact — a JSON-escaped slash (``\\/``) or a
    stray trailing ``\\`` (a model's JSON, a scraped href; 2026-10-06 stored
    ``mistral.ai/news/mistral-large-4/\\``). An unescaped backslash is never
    part of a real URL, and a URL without one is untouched.
    """
    if url and "\\" in url:
        url = url.replace("\\/", "/").rstrip("\\")
    if not url or "?" not in url:
        return url
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower().removeprefix("www.")
    except ValueError:
        return url
    per_host = _HOST_TRACKING_PARAMS.get(host, set())
    head, _, rest = url.partition("?")
    query, sep, fragment = rest.partition("#")
    if _is_x_post_page(parsed):
        return head + sep + fragment
    kept = []
    changed = False
    for seg in query.split("&"):
        key = seg.split("=", 1)[0].lower()
        if key.startswith(TRACKING_PARAM_PREFIXES) or key in TRACKING_PARAMS or key in per_host:
            changed = True
            continue
        kept.append(seg)
    if not changed:
        return url
    kept = [k for k in kept if k]  # a "&&" left by a dropped neighbour
    out = head + ("?" + "&".join(kept) if kept else "")
    return out + sep + fragment


async def resolve_short_urls(urls: list[str]) -> dict[str, str]:
    """Resolve known-shortener URLs to their destinations: ``{short: final}``.

    Follows each redirect chain only while the current host is still a known
    shortener — the destination page itself is never fetched (we want its URL,
    not its content, and an arbitrary tipped site shouldn't be hit from here).
    Requests go out with the plain httpx UA on purpose: t.co answers a plain
    client with a clean 301 + Location, while browser UAs get a JS
    interstitial page instead. Best-effort per URL — anything that doesn't
    resolve (timeout, hop limit, a non-redirect answer) is simply absent from
    the result, and non-shortener input URLs are ignored.
    """
    targets = [u for u in urls if is_shortlink(u)]
    if not targets:
        return {}
    out: dict[str, str] = {}
    async with httpx.AsyncClient(
        timeout=_SHORTLINK_TIMEOUT, follow_redirects=False
    ) as client:
        for url in targets:
            try:
                current = url
                for _ in range(_SHORTLINK_MAX_HOPS):
                    if not is_shortlink(current):
                        break
                    resp = await client.get(current)
                    location = resp.headers.get("location")
                    if resp.status_code in (301, 302, 303, 307, 308) and location:
                        current = urljoin(current, location)
                        continue
                    break
                # A chain that exhausted the hop limit still on a shortener
                # (loops, >max-hop chains) is unresolved — mapping to another
                # wrapper would defeat the purpose.
                if (
                    current != url
                    and not is_shortlink(current)
                    and current.lower().startswith(("http://", "https://"))
                ):
                    out[url] = current
            except Exception as exc:
                logger.warning("shortlink resolution failed for %s: %s", url, exc_text(exc))
    if out:
        logger.info("Resolved %d shortlink(s): %s", len(out),
                    "; ".join(f"{k} -> {v}" for k, v in out.items()))
    return out


def filter_since(items: list[RawItem], since: datetime | None) -> list[RawItem]:
    """Keep items newer than ``since``; always keep undated items.

    The shared recency policy for every adapter (RSS, X, web search): an item
    with no ``published_at`` is kept because we can't prove it's old, and the
    global URL-dedup in ``ingest`` catches repeats anyway. ``since`` and the item
    dates are normalised via ``to_utc`` before the compare — a stored cursor that
    a SQLite round-trip hands back NAIVE would otherwise raise "can't compare
    offset-naive and offset-aware datetimes" and crash the adapter to ``[]``."""
    if since is None:
        return items
    since = to_utc(since)
    return [it for it in items if it.published_at is None or _newer_than(to_utc(it.published_at), since)]


def _newer_than(published: datetime, since: datetime) -> bool:
    """``published > since``, at the precision the source gave.

    A date-only value (exactly midnight UTC: the web-search scouts report
    ``YYYY-MM-DD``, html index rows often carry a bare date) can't be ordered
    against a cursor inside the same day, so it is kept when its DATE is on or
    after the cursor's. The cursor advances to the newest item's value, and a
    strict compare used to drop every later post dated the cursor's day, for
    good (2026-11-07 audit, ITEM-1: the next morning's scout lost anything it
    dated like the previous run's newest find). The re-read costs nothing —
    ingest's global URL dedup absorbs the rows it already holds.

    Precision is inferred, not carried on RawItem, on purpose: RSS feeds that
    publish bare dates come through feedparser as midnight too, and no adapter
    would flag them. A genuine timestamp at exactly 00:00:00.000000 UTC is
    then read as date-only, and the cost is one re-read that dedup absorbs.
    """
    if (published.hour, published.minute, published.second, published.microsecond) == (0, 0, 0, 0):
        return published.date() >= since.date()
    return published > since
