"""X / Twitter adapter — recent posts from a specific set of accounts.

Reads the **official X API v2** user-timeline endpoint (`GET /2/users/{id}/tweets`)
with an **app-only Bearer Token**. We only watch a curated set of accounts (one
``Source`` row per handle), not the firehose, so this is a per-account "what's new
since the cursor" read — the exact shape of the adapter contract.

Cost & scoping (billing is per post *returned*, ~$0.005 on the official API):
- ``config["exclude"]`` (default ``config.X_DEFAULT_EXCLUDE`` = "retweets") drops
  only retweets, keeping replies + quotes. Replies are the biggest volume lever, so
  set "replies,retweets" (originals + quotes only) to cut cost; per-post counts are
  tracked per type in ``x_ingest_stats`` to tune this from real spend.
- ``since`` is passed as ``start_time`` so we only pull the window since last run;
  the global URL-dedup in ``ingest`` drops the boundary tweet on re-runs.
- ``config.X_MAX_TWEETS_PER_ACCOUNT`` caps tweets pulled per account per run; a
  read that stops there with more pages left files an ``x`` anomaly naming the
  account (the unread posts are the window's oldest, and the cursor passes them).
- The timeline endpoint needs a **numeric user id**, not a handle. We prefer a
  cached ``config["user_id"]`` (populated once by ``scripts/setup_x_sources.py
  --resolve``); if it's missing we resolve on the fly (one extra profile read) and
  log a hint — adapters don't write to the DB, so caching lives in that script.

Like every adapter, network/parse/auth failures degrade to ``[]`` with a log line
(swallowed per-source) so one flaky account never breaks a daily run.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import httpx

from ai_news import config
from ai_news.sources.base import (
    RawItem,
    SourceAdapter,
    exc_text,
    filter_since,
    is_first_read,
    parse_status_url,
    retry_transient,
    source_adapter,
    strip_tracking_params,
    to_utc,
)
from ai_news.storable import storable_json

if TYPE_CHECKING:
    from ai_news.models import Source

logger = logging.getLogger(__name__)

_MAX_PAGE = 100  # API hard max per page for the user-tweets timeline
_MIN_PAGE = 5  # API hard min for max_results
# Fields we ask for per tweet; created_at drives the cursor, referenced_tweets
# lets us tell quote-tweets/replies apart if a caller wants to.
# note_tweet: a long post's full text — the plain ``text`` field truncates
# past 280 chars, and whatever ``summary`` stores is what a Quick-Take card
# later quotes verbatim (the 2026-08-07 cards cut mid-sentence with no
# ellipsis because the timeline fetch didn't request it; the single-status
# lookup below always has).
_TWEET_FIELDS = "created_at,lang,public_metrics,referenced_tweets,note_tweet"
# A post's attached photos, videos and GIFs: the ``attachments.media_keys``
# expansion returns each one under ``includes.media`` (``post_media``). The
# timeline and the status lookup both ask for it; a 400 on the timeline
# retries without it, and off for the process (``_timeline_media``), and the
# lookup's own 400 fallback drops it with the Article field. X bills reads
# per post or user returned; its price list has no media read, so the media
# objects should cost nothing (from X's pricing page, 2026-12-18: confirm on
# the console after the first live day).
_MEDIA_EXPANSION = "attachments.media_keys"
_MEDIA_FIELDS = "type,url,preview_image_url,alt_text,duration_ms"
# Seconds between retry attempts on transient failures (monkeypatched to 0 in tests).
_RETRY_WAIT = 2.0


async def _get_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: dict | None = None,
    attempts: int = 2,
    note_failures: bool = True,
) -> httpx.Response:
    """GET with one retry on transient failures, on the adapter's authed client.

    The authed-client face of ``sources.base.retry_transient`` (``base.
    get_with_retry`` builds its own unauthenticated client per call, so the X
    adapter can't reuse it). Same policy: retry connect/TLS/read errors, 5xx,
    and the two retryable 4xx — 408 and, crucially here, **429**. X
    rate-limits per 15-minute window and per monthly post cap, and with ~60
    accounts fetched per run a burst 429 would otherwise silently zero an
    account for the day (the adapter swallows errors to ``[]``). A definitive
    4xx (401 bad token, 403, 404) raises immediately.
    """

    async def _attempt() -> httpx.Response:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        return resp

    return await retry_transient(
        _attempt,
        attempts=attempts,
        retry_wait=_RETRY_WAIT,
        on_terminal=_note_x_failure if note_failures else None,
    )


def _note_x_failure(exc: Exception) -> None:
    """Record a terminal X API failure in the anomaly ledger. Deliberately no
    per-account/endpoint detail: ~60 accounts failing the same way (a credit
    outage's 402s, a burst of 429s) dedupe onto one counted entry — the "X is
    broken today" signal the reviewer needs; journald has the per-request
    detail. The callers still degrade exactly as before."""
    from ai_news.anomalies import note_anomaly

    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        desc = f"HTTP {status}"
        if status == 429:
            desc += " (rate limit — or the monthly post cap / credits exhausted)"
        elif status in (402, 403):
            desc += " (a payment / plan / permission problem)"
        elif status == 401:
            desc += " (bad or revoked token)"
    else:
        desc = type(exc).__name__
    note_anomaly("x-api", f"X API request failed: {desc}")


def _note_capped(handle: str, cap: int) -> None:
    """A timeline read stopped at the per-account cap with more pages left.
    Names the account (our own seed handle, never third-party text) so the
    preview's OPERATIONAL NOTES says whose older posts are missing."""
    from ai_news.anomalies import note_anomaly

    logger.warning(
        "X @%s: stopped at the per-account cap (%d) with more posts left — "
        "the oldest posts since the last run were not read "
        "(X_MAX_TWEETS_PER_ACCOUNT)", handle, cap,
    )
    note_anomaly(
        "x",
        f"@{handle}: more than {cap} posts since the last run; the oldest "
        f"were not read (the per-account cap, X_MAX_TWEETS_PER_ACCOUNT)",
    )


def _parse_created_at(raw: str | None) -> datetime | None:
    """Parse X's RFC-3339 created_at (e.g. '2026-06-07T12:34:56.000Z')."""
    if not raw:
        return None
    try:
        # Python 3.11+ fromisoformat handles the trailing 'Z' and fractional secs.
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# Post types we count for cost tracking, in display order.
TWEET_KINDS = ("original", "quote", "reply", "retweet")


def classify_kind(tweet: dict) -> str:
    """Classify a tweet by its ``referenced_tweets`` into one of TWEET_KINDS.

    A retweet is a pure repost; a reply that also quotes is counted as a reply
    (its primary nature). Plain posts with no references are "original".
    """
    types = {r.get("type") for r in (tweet.get("referenced_tweets") or [])}
    if "retweeted" in types:
        return "retweet"
    if "replied_to" in types:
        return "reply"
    if "quoted" in types:
        return "quote"
    return "original"


def _tweet_text(tw: dict) -> str:
    """A post's full body — ``note_tweet.text`` (a long post) over the API's
    280-char ``text`` — with its HTML entities decoded. X's v2 API escapes
    ``&``, ``<`` and ``>`` in every text field (``r &gt; 1``, ``Davidson
    &amp; Houlden``), and a Quick-Take card quotes these words verbatim: until
    2026-09-22 nothing decoded them, so every surface escaped them a second
    time and readers saw ``r &gt; 1`` / ``&amp;amp;`` in the cards.

    Exactly those three entities are decoded — not ``html.unescape``, which
    also reads the HTML5 legacy semicolon-less names (``&not``, ``&copy``,
    ``&times`` …) and would rewrite an author's own characters in a card
    whose whole contract is verbatim quotation (#677 review). ``&amp;`` goes
    last so a literal ``&amp;lt;`` decodes to ``&lt;``, not ``<``."""
    text = ((tw.get("note_tweet") or {}).get("text") or tw.get("text") or "").strip()
    return _decode_entities(text)


def _decode_entities(text: str) -> str:
    """The three entities X's v2 API escapes (see :func:`_tweet_text`)."""
    return text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


# ``Item.engagement`` key: the post's attached media (``post_media`` entries,
# then each one's reading by ``pipeline.media``). Written by ingest for a
# timeline post and by ``itemops.note_x_media`` for a looked-up one; read by
# ``prompts.media_lines``. Not a signal: the signals whitelist never renders it.
X_MEDIA_KEY = "x_media"
# X attaches at most four photos, or one video or GIF, to a post.
MEDIA_MAX_PER_POST = 4
# X's own limit on alt text.
MEDIA_ALT_MAX_CHARS = 1000
_MEDIA_KINDS = ("photo", "video", "animated_gif")
# The one host an image is ever fetched from (``pipeline.media``): photos sit
# under /media/, video and GIF preview frames under *_thumb/. Anything else a
# media object names (a redirect, another host, a query string) is no image
# we read: the entry is kept, marked unseeable, so the editor still learns
# the post carries something it has not seen.
_MEDIA_SRC_RE = re.compile(r"https://pbs\.twimg\.com/[A-Za-z0-9_\-./]{1,300}")


def _clean_alt(raw: object) -> str:
    """Alt text an author wrote, as data: entities decoded like post text,
    control and invisible characters dropped, whitespace collapsed, capped."""
    if not isinstance(raw, str):
        return ""
    text = _decode_entities(raw[: MEDIA_ALT_MAX_CHARS * 2])
    text = "".join(
        " " if ch.isspace() else ch
        for ch in text
        if ch.isspace() or unicodedata.category(ch)[0] != "C"
    )
    return " ".join(text.split())[:MEDIA_ALT_MAX_CHARS]


# Why an attachment was not seen, as the models read it ("not seen (…)").
# ``pipeline.media`` writes them; ``clean_media`` keeps no other text there,
# because the line renders outside the fence.
UNSEEN_NO_IMAGE = "X gave no image for it"
UNSEEN_GONE = "X no longer serves the image"
UNSEEN_LOAD = "the image could not be loaded"
UNSEEN_READ = "the read failed"
UNSEEN_CAP = "over the reading cap"
UNSEEN_TIME = "the reading ran out of time"
UNSEEN_OFF = "image reading is switched off"
UNSEEN_REASONS = frozenset({UNSEEN_NO_IMAGE, UNSEEN_GONE, UNSEEN_LOAD, UNSEEN_READ,
                            UNSEEN_CAP, UNSEEN_TIME, UNSEEN_OFF})
# How many times ``pipeline.media`` may try one attachment.
MEDIA_MAX_TRIES = 2


def clean_media(entries: object) -> list[dict]:
    """The one door for stored media entries: a list of ``{"kind", "src"?,
    "alt"?, "secs"?}`` dicts, at most ``MEDIA_MAX_PER_POST``, each field
    checked. ``src`` survives only as an allowlisted image URL
    (``_MEDIA_SRC_RE``); ``kind`` only as one of X's three; ``secs`` only as
    a whole number. Anything else is dropped. Reading results already on an
    entry (``seen``, the reading's one-sentence gist; ``more``, its detail;
    both written by ``pipeline.media``) are kept as clamped strings;
    ``unseen``, why nobody saw it, only as one of ``UNSEEN_REASONS``; and
    ``tries``, how many reads were tried, only as a small whole number. So
    the function is safe to run on a stored list."""
    out: list[dict] = []
    if not isinstance(entries, list):
        return out
    for e in entries:
        if len(out) >= MEDIA_MAX_PER_POST:
            break
        if not isinstance(e, dict) or e.get("kind") not in _MEDIA_KINDS:
            continue
        entry: dict = {"kind": e["kind"]}
        src = e.get("src")
        if isinstance(src, str) and _MEDIA_SRC_RE.fullmatch(src):
            entry["src"] = src
        alt = _clean_alt(e.get("alt"))
        if alt:
            entry["alt"] = alt
        secs = e.get("secs")
        if isinstance(secs, int) and not isinstance(secs, bool) and 0 <= secs < 86400:
            entry["secs"] = secs
        for key in ("seen", "more"):
            v = e.get(key)
            if isinstance(v, str) and v.strip():
                entry[key] = v.strip()[:2000]
        unseen = e.get("unseen")
        if isinstance(unseen, str) and unseen in UNSEEN_REASONS:
            entry["unseen"] = unseen
        tries = e.get("tries")
        if isinstance(tries, int) and not isinstance(tries, bool) and 0 < tries <= 9:
            entry["tries"] = tries
        out.append(entry)
    return out


def post_media(tw: dict, media_by_key: dict[str, dict]) -> list[dict]:
    """The media ``tw`` carries, in its own order, from a response's
    ``includes.media`` (``media_by_key``): ``clean_media`` entries, [] for
    none. A photo's image is its ``url``; a video's or GIF's is its preview
    frame (``preview_image_url``), and its length rides as ``secs``. A key
    the response did not expand still counts as an attachment we have not
    seen, rather than vanishing."""
    attachments = tw.get("attachments")
    keys = attachments.get("media_keys") if isinstance(attachments, dict) else None
    if not isinstance(keys, list):
        return []  # none, or a shape X never documented: no media, never a crash
    raw: list[dict] = []
    for key in keys[:MEDIA_MAX_PER_POST]:
        if not isinstance(key, (str, int)) or isinstance(key, bool):
            continue
        m = media_by_key.get(str(key))
        m = m if isinstance(m, dict) else {}
        kind = m.get("type")
        if kind not in _MEDIA_KINDS:
            # Not expanded (or a type X adds later): an attachment all the
            # same, typed by its key's prefix (X's ``3_`` photo, ``16_`` GIF;
            # ``7_`` and ``13_`` are video).
            prefix = str(key).split("_", 1)[0]
            kind = {"3": "photo", "16": "animated_gif"}.get(prefix, "video")
        entry: dict = {"kind": kind}
        entry["src"] = m.get("url") if kind == "photo" else m.get("preview_image_url")
        entry["alt"] = m.get("alt_text")
        ms = m.get("duration_ms")
        if isinstance(ms, (int, float)) and not isinstance(ms, bool) and ms > 0:
            entry["secs"] = int(round(ms / 1000))
        raw.append(entry)
    return clean_media(raw)


def media_summary(entries: list[dict]) -> str:
    """One line naming a post's attachments for a model that will not see
    them (the tips extractor): counts, each video's length, and the author's
    alt text where there is some. Plain text; callers fence it."""
    parts = []
    for i, e in enumerate(entries, 1):
        kind = {"photo": "image", "animated_gif": "GIF"}.get(e.get("kind"), "video")
        part = f"{kind} {i}"
        if e.get("secs"):
            part += f" ({e['secs'] // 60}:{e['secs'] % 60:02d})"
        if e.get("alt"):
            part += f", alt text: {_clip(e['alt'], 300)}"
        parts.append(part)
    return "Attached media (not seen): " + "; ".join(parts)


def _media_by_key(payload: dict) -> dict[str, dict]:
    """``includes.media`` keyed by ``media_key``."""
    return {
        str(m.get("media_key")): m
        for m in ((payload.get("includes") or {}).get("media") or [])
        if isinstance(m, dict) and m.get("media_key")
    }


# ``Item.engagement`` key: the display name the X API gave for the row's
# author (``user.name``), cleaned. Written by ``itemops.note_x_author`` when a
# post is looked up; read by ``digest.x_author_name``. Not a signal: the
# prompts' whitelist (``prompts._signals_line``) never renders it.
X_NAME_KEY = "x_name"
# X's own limit on a display name. NFKC can lengthen one, so it is enforced.
DISPLAY_NAME_MAX_CHARS = 50
# The punctuation a printed name may keep, beside letters, digits and spaces.
_NAME_PUNCTUATION = frozenset(".,'’-–—&!?/:()·")


def clean_display_name(raw: object) -> str:
    """An account's display name made safe to print beside our own words, or
    "" when nothing usable is left (the caller then prints the handle alone).

    A display name is free text its owner sets: emoji, a tagline, markup, a
    second "@handle", control characters. Kept: letters and digits of any
    script (NFKC-folded, so styled lookalike letters read as plain ones), the
    marks that belong to a letter (two at most: no stacked "zalgo"), spaces,
    and ``_NAME_PUNCTUATION``. Everything else is dropped: emoji and symbols,
    "@" (the handle is printed by us, once), square brackets, braces, angle
    brackets and markup characters, and every control or invisible character.
    Whitespace of any kind, line breaks included, collapses to one space; the
    result is capped at ``DISPLAY_NAME_MAX_CHARS`` on a word; a name with no
    letter or digit left is no name. Callers still escape the result.
    """
    if not isinstance(raw, str):
        return ""
    out: list[str] = []
    marks = 0          # combining marks kept on the current letter
    on_letter = False  # the last character seen was a kept letter or its mark
    for ch in unicodedata.normalize("NFKC", raw[:400]):
        kind = unicodedata.category(ch)
        if kind[0] in "LN":
            out.append(ch)
            marks, on_letter = 0, kind[0] == "L"
            continue
        if kind in ("Mn", "Mc") and on_letter and marks < 2 and not _is_variation_selector(ch):
            out.append(ch)
            marks += 1
            continue
        on_letter = False
        if kind[0] == "Z" or ch.isspace():
            out.append(" ")
        elif ch in _NAME_PUNCTUATION:
            out.append(ch)
    name = re.sub(r"\(\s*\)", " ", "".join(out))  # a bracket cleaning emptied
    name = " ".join(name.split()).strip(" ,-–—&/:·")
    if not any(ch.isalnum() for ch in name):
        return ""
    if len(name) > DISPLAY_NAME_MAX_CHARS:
        cut = name[:DISPLAY_NAME_MAX_CHARS]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        name = cut.rstrip(" ,-–—&/:·(") + "…"
    return name


def _is_variation_selector(ch: str) -> bool:
    """An emoji's presentation selector: a mark, but never a letter's."""
    return "\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef"


def parse_tweets(payload: dict, handle: str) -> list[RawItem]:
    """Map an X API v2 user-tweets response into RawItems (pure — no network).

    Public for tests. ``payload`` is the decoded JSON; tweets live under ``data``
    (absent/empty when the window has no posts).
    """
    items: list[RawItem] = []
    media_by_key = _media_by_key(payload)
    for tw in payload.get("data") or []:
        tweet_id = str(tw.get("id") or "").strip()
        # A long post's full body lives in note_tweet; ``text`` is the API's
        # 280-char truncation (mirrors the single-status parse). Entities decoded.
        text = _tweet_text(tw)
        if not tweet_id or not text:
            continue
        # v2 doesn't return a tweet URL; build the canonical one from handle + id.
        url = f"https://x.com/{handle}/status/{tweet_id}"
        # Tweets have no title — use a one-line, truncated form of the text; keep
        # the full text as the summary (the scoring input).
        title = " ".join(text.split())
        if len(title) > 200:
            title = title[:200].rsplit(" ", 1)[0] + "…"
        # Poll-time traction from public_metrics (already in _TWEET_FIELDS) —
        # importance evidence for scoring/assembly. Ingest re-sanitises to
        # ints, so just pick the two headline numbers when present.
        metrics = tw.get("public_metrics") or {}
        engagement = {
            key: metrics[src]
            for key, src in (("x_likes", "like_count"), ("x_reposts", "retweet_count"))
            if isinstance(metrics, dict)
            and isinstance(metrics.get(src), (int, float))
        } or None
        items.append(
            RawItem(
                url=url,
                title=title,
                source_key=f"x:{handle}",
                external_id=tweet_id,
                author=f"@{handle}",
                summary=text,
                published_at=_parse_created_at(tw.get("created_at")),
                kind=classify_kind(tw),
                engagement=engagement,
                media=post_media(tw, media_by_key) or None,
                raw=tw,
            )
        )
    return items


def _log_cost(handle: str, items: list[RawItem]) -> None:
    """Emit a per-account, per-type cost line for the run logs (live visibility).

    The durable record is in ``x_ingest_stats`` (written by ingest); this is the
    at-a-glance version captured in the pipeline / admin run logs.
    """
    if not items:
        logger.info("X @%s: 0 new posts since cursor", handle)
        return
    counts = Counter(it.kind or "original" for it in items)
    breakdown = " ".join(f"{k}={counts[k]}" for k in TWEET_KINDS if counts.get(k))
    est = len(items) * config.X_COST_PER_POST_USD
    logger.info("X @%s: %d posts ingested (%s) ≈ $%.4f", handle, len(items), breakdown, est)


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {config.X_API_BEARER_TOKEN}"}


async def _resolve_one(client: httpx.AsyncClient, handle: str) -> str | None:
    """Resolve a single handle → numeric user id (one profile read). None on error."""
    try:
        resp = await _get_with_retry(
            client, f"{config.X_API_BASE}/users/by/username/{handle}"
        )
        return (resp.json().get("data") or {}).get("id")
    except Exception as exc:
        logger.warning("X user lookup failed for @%s: %s", handle, exc_text(exc))
        return None


async def resolve_user_ids(handles: list[str]) -> dict[str, str]:
    """Batch-resolve handles → user ids (handle keys lowercased).

    Uses ``GET /2/users/by?usernames=`` (≤100 per call). Used by
    ``scripts/setup_x_sources.py --resolve`` to cache ids onto each Source's
    config so steady-state runs pay nothing for lookups. Returns only the handles
    that resolved; missing/erroring ones are simply absent.
    """
    if not config.X_API_BEARER_TOKEN or not handles:
        return {}
    out: dict[str, str] = {}
    async with httpx.AsyncClient(
        timeout=config.X_FETCH_TIMEOUT, headers=_auth_headers()
    ) as client:
        for start in range(0, len(handles), 100):
            chunk = handles[start : start + 100]
            try:
                resp = await _get_with_retry(
                    client,
                    f"{config.X_API_BASE}/users/by",
                    params={"usernames": ",".join(chunk)},
                )
                for user in resp.json().get("data") or []:
                    uname = user.get("username")
                    uid = user.get("id")
                    if uname and uid:
                        out[uname.lower()] = str(uid)
            except Exception as exc:
                logger.warning("X batch user lookup failed (%d handles): %s", len(chunk),
                               exc_text(exc))
    return out


# --- Single-status lookup (tips enrichment) ----------------------------------
#
# x.com is a login-walled JS app, so the LLM-side web_fetch tool cannot read a
# tweet — a forwarded tweet link used to degrade to a slug title ("Post by
# @karpathy on X") with no content. These helpers resolve status URLs through
# the same official API the timeline adapter uses, so callers (the tips
# extractor) can hand the model the actual tweet text + the author's
# self-thread. Same failure contract as the adapter: any error degrades to
# "no context" (empty dict), never raises to the caller.

# ``parse_status_url`` (which URL is a post, and which post) lives in
# ``sources.base`` beside the URL strip that asks it the same question; it is
# imported above and stays this module's name for every caller.
# Extra fields for single-status lookups: author_id links the expansion,
# conversation_id keys the self-thread search (note_tweet — a long post's
# full text — now rides the base _TWEET_FIELDS, shared with the timeline).
# entities carries each t.co wrapper's real destination (``_post_links``):
# the post TEXT only ever shows the wrapper, so a tipped research thread's
# paper reached the tips step and both editors as "https://t.co/…" and the
# thread ran as a card with its paper un-run (retro 2026-09-25). Billing is
# per post, not per field.
_LOOKUP_BASE_FIELDS = _TWEET_FIELDS + ",conversation_id,author_id,entities"
# X-native content behind a post (2026-10-03, the 10-02 retro's ask — the
# editor met "X pages can't be fetched" on 09-29 and 10-02): ``article`` is an
# X Article's body (the post IS the essay; its text is only a t.co link), and
# the ``referenced_tweets.id`` expansion returns the post a post QUOTES under
# ``includes.tweets``, with their authors via ``referenced_tweets.id.author_id``.
# Both are unverified against the live API from here (no token): X's own
# OpenAPI spec has moved to post-era names (``post.fields``,
# ``referenced_posts``) while the classic names this adapter uses still work,
# so a 400 on this request falls back to the base one (:func:`_lookup_statuses`)
# — an unknown field must never cost us the post. X can't expand one
# reference type alone, so a reply's parent and a retweet's original come back
# too: every included post is billed (and tallied in ``posts_read``), though
# only the quoted one is used (``_quoted_context``).
_LOOKUP_TWEET_FIELDS = _LOOKUP_BASE_FIELDS + ",article,attachments"
_LOOKUP_EXPANSIONS = (
    "author_id,referenced_tweets.id,referenced_tweets.id.author_id,"
    + _MEDIA_EXPANSION
)
_THREAD_MAX_TWEETS = 20  # self-thread continuation cap per status
_POST_LINKS_MAX = 5  # outbound links kept per status (root + self-thread)
# render() budgets: the tips prompt fences a whole block at 4000 chars, so the
# quoted post and an Article each get a clip, ahead of the self-thread.
_QUOTED_RENDER_CHARS = 600
_ARTICLE_RENDER_CHARS = 1800
# A post whose text is nothing but t.co links — an X Article's own post.
_LINKS_ONLY_RE = re.compile(r"\s*(?:https?://t\.co/\w+\s*)*")


@dataclass
class StatusContext:
    """One looked-up X post: the author's verbatim words + display metadata.

    ``render()`` is the tips prompt's plain-text block; ``own_text()`` is just
    the author's words (root post + self-thread, and the X Article when the
    post publishes one) — the form safe to store as an Item summary, where a
    Quick-Take card would quote it verbatim (no "Post by …" header,
    engagement metadata or QUOTED post bleeding into a quote: someone else's
    words are ``quoted``, rendered under the post, never in ``own_text``).
    """

    handle: str | None
    name: str | None
    created_at: str | None
    text: str
    thread_texts: list[str]
    metrics: dict
    # The post's own outbound links (root, then self-thread), t.co expanded —
    # never X links (media, quoted posts). Kept OUT of own_text(): a card
    # quotes the post as written.
    links: list[str] = field(default_factory=list)
    # The post's canonical status URL (x.com/<handle>/status/<id>).
    url: str = ""
    # An X Article the post publishes (``_article``): "" when none.
    article_title: str = ""
    article_text: str = ""
    # The post this one quotes, when the lookup's expansion returned it.
    quoted: "StatusContext | None" = None
    # The post's attached photos, videos and GIFs (``post_media`` entries):
    # ``itemops.note_x_media`` stores them on the Item, where
    # ``pipeline.media`` reads them. Never part of own_text().
    media: list[dict] = field(default_factory=list)

    @property
    def author(self) -> str | None:
        return f"@{self.handle}" if self.handle else None

    @property
    def display_name(self) -> str:
        """The account's display name, entity-decoded like the post's text
        and cleaned for print (``clean_display_name``); "" when none."""
        return clean_display_name(_decode_entities(self.name or ""))

    @property
    def headline(self) -> str:
        """One line for an Item title: the Article's title when the post
        publishes one (its own text is just a t.co link), else the post's
        text — cut at 200 chars, the adapter's tweet-title convention."""
        title = " ".join((self.article_title or self.text).split())
        if len(title) > 200:
            title = title[:200].rsplit(" ", 1)[0] + "…"
        return title

    def own_text(self) -> str:
        body = self.text
        if self.article_title or self.article_text:
            lead = "" if _LINKS_ONLY_RE.fullmatch(self.text) else self.text
            body = "\n\n".join(
                p for p in (lead, self.article_title, self.article_text) if p
            )
        return "\n\n".join([body, *self.thread_texts]).strip()

    def render(self) -> str:
        """The plain-text context block (tweet + self-thread + engagement)."""
        who = self.author or "unknown author"
        if self.name and self.name.lower() != (self.handle or "").lower():
            who += f" ({self.name})"
        lines = [f"Post by {who}" + (f" at {self.created_at}" if self.created_at else "") + ":"]
        lines.append(self.text)
        if self.metrics.get("like_count") is not None:
            lines.append(
                f"[engagement: {self.metrics.get('like_count', 0)} likes, "
                f"{self.metrics.get('retweet_count', 0)} reposts, "
                f"{self.metrics.get('reply_count', 0)} replies]"
            )
        # Links BEFORE the thread: the tips prompt fences this block at 4000
        # chars, and a long self-thread would otherwise cut the expanded URLs
        # off the end, leaving the extractor only t.co again (#717 review).
        if self.links:
            lines.append("Links in the post (its t.co links, expanded):")
            lines.extend(f"- {url}" for url in self.links)
        if self.quoted is not None:
            q = self.quoted
            lines.append(
                f"Quoting {q.author or 'another post'}"
                + (f" ({q.url})" if q.url else "") + ":"
            )
            lines.append(_clip(q.own_text(), _QUOTED_RENDER_CHARS))
        if self.article_title or self.article_text:
            lines.append("X Article (the long-form piece this post publishes):")
            if self.article_title:
                lines.append(f"Title: {self.article_title}")
            if self.article_text:
                lines.append(_clip(self.article_text, _ARTICLE_RENDER_CHARS))
        if self.media:
            lines.append(media_summary(self.media))
        if self.thread_texts:
            lines.append(f"Thread continuation by {who}:")
            for i, text in enumerate(self.thread_texts, 1):
                lines.append(f"({i}) {text}")
        return "\n".join(lines)


def _post_links(tweets: list[dict]) -> list[str]:
    """The real destinations of the t.co links in ``tweets``, in order, deduped.

    Reads ``entities.urls`` (``unwound_url`` — the final hop — over
    ``expanded_url``). A long post's full-body entities sit under
    ``note_tweet.entities`` and are read first: the top-level ``entities``
    only cover the 280-char teaser, so a paper linked near the end of a long
    research announcement was otherwise never seen (#707 review). X's own
    links are dropped: an attached photo or video expands to the post's own
    ``/photo/1`` URL, a quoted post (or a long post's teaser self-link) to a
    status URL, none of which is a piece the post links OUT to. Trackers are
    stripped at the door like every other URL entry point.
    """
    out: list[str] = []
    for tw in tweets:
        ents = [
            *(((tw.get("note_tweet") or {}).get("entities") or {}).get("urls") or []),
            *((tw.get("entities") or {}).get("urls") or []),
        ]
        for ent in ents:
            if not isinstance(ent, dict):
                continue
            url = str(ent.get("unwound_url") or ent.get("expanded_url") or "").strip()
            m = re.match(r"https?://([^/?#]+)", url, re.I)
            if not m:
                continue
            host = m.group(1).lower().rsplit("@", 1)[-1].split(":", 1)[0]
            if host.startswith("www."):
                host = host[4:]
            if host in ("x.com", "twitter.com", "mobile.twitter.com", "t.co"):
                continue
            url = strip_tracking_params(url)
            if url not in out:
                out.append(url)
    return out[:_POST_LINKS_MAX]


def _clip(text: str, limit: int) -> str:
    """``text`` cut at a word boundary to ``limit`` chars, marked with "…"."""
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "…"


def _article(tw: dict) -> tuple[str, str]:
    """An X Article's ``(title, body)`` from the post's ``article`` field;
    ``("", "")`` when the post publishes none.

    The field's shape is undocumented — X's OpenAPI types it as a bare
    object, and its expansions (``article.cover_media``,
    ``article.media_entities``) fit the reported ``{title, preview_text,
    plain_text, cover_media, media_entities, entities}`` — so the body is
    ``plain_text``, falling back to the ``preview_text`` teaser. An article
    carrying neither is logged with the keys it DID carry, so the journal
    answers the open question the first time one is looked up."""
    art = tw.get("article")
    if not isinstance(art, dict) or not art:
        return "", ""

    def _str(key: str) -> str:
        v = art.get(key)
        return _decode_entities(v.strip()) if isinstance(v, str) else ""

    title, body = _str("title"), _str("plain_text") or _str("preview_text")
    if title or body:
        logger.info("X post %s publishes an X Article (%d chars read)",
                    tw.get("id"), len(body))
    else:
        logger.info("X post %s carries an article field with no title or "
                    "plain_text (keys: %s)", tw.get("id"),
                    ", ".join(sorted(str(k) for k in art)[:15]))
    return title, body


def _status_url(tw: dict, user: dict | None) -> str:
    """The canonical status URL for a looked-up post ("" with no id)."""
    tweet_id = str(tw.get("id") or "").strip()
    if not tweet_id:
        return ""
    handle = (user or {}).get("username")
    return f"https://x.com/{handle}/status/{tweet_id}" if handle else (
        f"https://x.com/i/web/status/{tweet_id}"
    )


def _status_context(
    tw: dict, user: dict | None, thread_texts: list[str], links: list[str] | None = None,
    quoted: StatusContext | None = None, media_by_key: dict[str, dict] | None = None,
) -> StatusContext:
    """Build the structured context for one looked-up tweet.

    A long post's ``text`` is a truncated teaser ending in a t.co self-link;
    ``note_tweet.text`` (requested via ``_LOOKUP_TWEET_FIELDS``) carries the
    full body — prefer it, since this text is what a Quick-Take card quotes
    as the author's verbatim words (entities decoded — ``_tweet_text``).
    """
    text = _tweet_text(tw)
    article_title, article_text = _article(tw)
    return StatusContext(
        handle=(user or {}).get("username") or None,
        name=(user or {}).get("name") or None,
        created_at=tw.get("created_at") or None,
        text=text,
        thread_texts=list(thread_texts),
        metrics=dict(tw.get("public_metrics") or {}),
        links=list(links if links is not None else _post_links([tw])),
        url=_status_url(tw, user),
        article_title=article_title,
        article_text=article_text,
        quoted=quoted,
        media=post_media(tw, media_by_key or {}),
    )


def _quoted_context(
    tw: dict, ref_posts: dict[str, dict], users: dict[str, dict],
    media_by_key: dict[str, dict] | None = None,
) -> StatusContext | None:
    """The post ``tw`` quotes, from the lookup's ``includes.tweets`` — None
    when it quotes nothing, or the expansion didn't return it (a deleted or
    protected post, or the 400 fallback). One level only: a quote of a quote
    is the quoted post's business, and every level is another billed read."""
    for ref in tw.get("referenced_tweets") or []:
        if not isinstance(ref, dict) or ref.get("type") != "quoted":
            continue
        qt = ref_posts.get(str(ref.get("id") or ""))
        if qt and _tweet_text(qt):
            return _status_context(
                qt, users.get(str(qt.get("author_id") or "")), [],
                media_by_key=media_by_key,
            )
    return None


async def _fetch_self_thread(
    client: httpx.AsyncClient, conversation_id: str, username: str, root_id: str
) -> tuple[list[dict], int]:
    """The author's own follow-up posts in a conversation, oldest first — the
    raw tweet dicts (text via ``_tweet_text``, links via ``_post_links``) —
    and the number of posts the search RETURNED, which is what X bills: up to
    100 are read so the kept ``_THREAD_MAX_TWEETS`` are the thread's OLDEST
    (search/recent is newest-first, and an author busy replying to commenters
    would otherwise crowd the continuation out), so the kept count
    understates the bill (#717 review).

    Uses ``GET /2/tweets/search/recent`` (covers the last 7 days — tips are
    fresh, so that window fits). The endpoint needs a higher API tier than
    timeline reads on some plans; a 403 raises so the caller can stop trying
    threads for the rest of the batch, everything else degrades to [].
    """
    # note_failures=False: the caller treats a 403 here as "search/recent
    # isn't on this API tier" and degrades to root-posts-only by design — an
    # expected plan limitation must not become a daily OPERATIONAL NOTES entry.
    resp = await _get_with_retry(
        client,
        f"{config.X_API_BASE}/tweets/search/recent",
        note_failures=False,
        params={
            "query": f"conversation_id:{conversation_id} from:{username}",
            "tweet.fields": "created_at,entities",
            "max_results": 100,
        },
    )
    tweets = storable_json(resp.json()).get("data") or []
    returned = len(tweets)
    tweets = [tw for tw in tweets if str(tw.get("id")) != root_id and tw.get("text")]
    # search/recent returns newest-first; a thread reads oldest-first.
    tweets.sort(key=lambda tw: tw.get("created_at") or "")
    # ``_tweet_text`` is the one decode door; it prefers ``note_tweet.text``,
    # which this request does not ask for (``tweet.fields`` above), so a
    # continuation is the 280-char ``text`` today — adding ``note_tweet`` to
    # that field list would switch thread quotes to full bodies, and costs
    # the same per post.
    return tweets[:_THREAD_MAX_TWEETS], returned


async def _lookup_statuses(client: httpx.AsyncClient, ids: list[str]) -> dict:
    """``GET /2/tweets`` for ``ids`` with the Article field and the quoted-post
    and media expansions (``_LOOKUP_TWEET_FIELDS`` / ``_LOOKUP_EXPANSIONS``), retried
    ONCE as the base request on a 400 — the one status an unaccepted field or
    expansion name would draw (see ``_LOOKUP_TWEET_FIELDS``). The fallback is
    a WARNING with X's own error text, not a reviewer-visible anomaly: it
    costs nothing the lookup had before. Any other failure is noted like
    every X call."""
    url = f"{config.X_API_BASE}/tweets"
    params = {
        "ids": ",".join(ids),
        "tweet.fields": _LOOKUP_TWEET_FIELDS,
        "expansions": _LOOKUP_EXPANSIONS,
        "user.fields": "username,name",
        "media.fields": _MEDIA_FIELDS,
    }
    try:
        resp = await _get_with_retry(client, url, params=params, note_failures=False)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code != 400:
            _note_x_failure(exc)
            raise
        logger.warning(
            "X status lookup refused the Article field / quoted-post or media expansion "
            "(HTTP 400: %s) — retrying without them",
            exc.response.text[:300],
        )
        params.update({"tweet.fields": _LOOKUP_BASE_FIELDS, "expansions": "author_id"})
        params.pop("media.fields")
        resp = await _get_with_retry(client, url, params=params)
    except Exception as exc:
        _note_x_failure(exc)
        raise
    # Stored without passing RawItem, which cleans the timeline's posts.
    return storable_json(resp.json())


async def fetch_status_contexts(
    urls: list[str], *, max_tweets: int = 10, include_threads: bool = True
) -> dict[str, str]:
    """Resolve x.com/twitter.com status URLs to readable text blocks.

    The formatted-string face of :func:`fetch_statuses` (the tips prompt's
    shape); same contract, values rendered via ``StatusContext.render()``.
    """
    return {
        url: ctx.render()
        for url, ctx in (
            await fetch_statuses(
                urls, max_tweets=max_tweets, include_threads=include_threads
            )
        ).items()
    }


async def fetch_statuses(
    urls: list[str], *, max_tweets: int = 10, include_threads: bool = True
) -> dict[str, "StatusContext"]:
    """Resolve x.com/twitter.com status URLs to their actual content.

    Returns ``{original_url: StatusContext}`` for every URL that is a
    status link AND resolved through the API; other URLs are simply absent.
    Billing is per post returned (like the timeline reads), so ``max_tweets``
    caps the batch and ``_THREAD_MAX_TWEETS`` caps each self-thread. No token /
    no status URLs / any API failure → ``{}`` or a partial dict, never an
    exception (mirrors the adapter's degrade-to-[] contract).
    """
    if not config.x_ingest_enabled():
        return {}
    by_id: dict[str, list[str]] = {}  # tweet_id -> [urls that point at it]
    for url in urls:
        parsed = parse_status_url(url)
        if parsed is None:
            continue
        _, tweet_id = parsed
        if tweet_id not in by_id and len(by_id) >= max_tweets:
            continue
        by_id.setdefault(tweet_id, []).append(url)
    if not by_id:
        return {}

    out: dict[str, StatusContext] = {}
    try:
        async with httpx.AsyncClient(
            timeout=config.X_FETCH_TIMEOUT, headers=_auth_headers()
        ) as client:
            payload = await _lookup_statuses(client, list(by_id))
            includes = payload.get("includes") or {}
            users = {str(u.get("id")): u for u in includes.get("users") or []}
            # Quoted posts and reply parents — each one a billed read.
            ref_posts = {str(t.get("id")): t for t in includes.get("tweets") or []}
            media_by_key = _media_by_key(payload)
            posts_read = len(ref_posts)
            threads_available = include_threads
            for tw in payload.get("data") or []:
                tweet_id = str(tw.get("id") or "")
                if tweet_id not in by_id or not tw.get("text"):
                    continue
                posts_read += 1
                user = users.get(str(tw.get("author_id") or ""))
                thread: list[dict] = []
                conversation_id = str(tw.get("conversation_id") or "")
                username = (user or {}).get("username") or ""
                if threads_available and conversation_id and username:
                    try:
                        thread, returned = await _fetch_self_thread(
                            client, conversation_id, username, tweet_id
                        )
                        posts_read += returned
                    except httpx.HTTPStatusError as exc:
                        if exc.response.status_code == 403:
                            # search/recent isn't on this API tier — root
                            # tweets still resolve, just without threads.
                            logger.info(
                                "X thread lookup unavailable on this API tier "
                                "(403 on tweets/search/recent) — continuing "
                                "with root posts only"
                            )
                            threads_available = False
                        else:
                            logger.warning(
                                "X thread lookup failed for %s: %s", tweet_id, exc
                            )
                    except Exception as exc:
                        logger.warning(
                            "X thread lookup failed for %s: %s", tweet_id, exc
                        )
                ctx = _status_context(
                    tw, user, [_tweet_text(t) for t in thread],
                    links=_post_links([tw, *thread]),
                    quoted=_quoted_context(tw, ref_posts, users, media_by_key),
                    media_by_key=media_by_key,
                )
                for url in by_id[tweet_id]:
                    out[url] = ctx
            if posts_read:
                logger.info(
                    "X status lookup: %d post(s) read for %d link(s) ≈ $%.4f",
                    posts_read, len(out), posts_read * config.X_COST_PER_POST_USD,
                )
    except Exception as exc:
        logger.warning("X status lookup failed (%d link(s)): %s", len(by_id), exc_text(exc))
    return out


# The timeline's media request (see ``_MEDIA_EXPANSION``). ``ok`` turns off
# for the rest of the process once X refused it with a 400 and the same page
# without it came back, so a refusal costs one extra request, not one a page.
# A 400 the plain page gets too is not the media's fault and changes nothing.
_TIMELINE_MEDIA_PARAMS = {
    "tweet.fields": _TWEET_FIELDS + ",attachments",
    "expansions": _MEDIA_EXPANSION,
    "media.fields": _MEDIA_FIELDS,
}
_timeline_media = {"ok": True}


async def _timeline_page(
    client: httpx.AsyncClient, user_id: str, params: dict
) -> httpx.Response:
    """One user-timeline page, asking for the posts' media; on a 400 with the
    media request in it, the same page again without it. Media never costs
    us the posts: a 400 here would otherwise zero every account (the reason
    the Article field stays off this read). A WARNING with X's error text,
    no anomaly: the run loses only the pictures, and says so per post."""
    url = f"{config.X_API_BASE}/users/{user_id}/tweets"
    plain = {k: v for k, v in params.items() if k not in _TIMELINE_MEDIA_PARAMS}
    plain["tweet.fields"] = _TWEET_FIELDS
    if "media.fields" not in params or not _timeline_media["ok"]:
        return await _get_with_retry(client, url, params=plain)
    try:
        return await _get_with_retry(client, url, params=params, note_failures=False)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code != 400:
            _note_x_failure(exc)
            raise
        refusal = exc.response.text[:300]
    except Exception as exc:
        _note_x_failure(exc)
        raise
    resp = await _get_with_retry(client, url, params=plain)
    if _timeline_media["ok"]:
        _timeline_media["ok"] = False
        logger.warning(
            "X timeline refused the media request (HTTP 400: %s) — reading "
            "posts without their media until the process restarts",
            refusal,
        )
    return resp


@source_adapter
class XAdapter(SourceAdapter):
    type = "x"

    def _handle(self, source: "Source") -> str | None:
        return (source.config or {}).get("handle")

    async def fetch_new(self, source: "Source", since: datetime | None) -> list[RawItem]:
        if not config.x_ingest_enabled():
            logger.warning("X adapter: no X_API_BEARER_TOKEN set — skipping %s", source.key)
            return []
        handle = self._handle(source)
        if not handle:
            logger.warning("X source %s has no handle in config — skipping", source.key)
            return []

        cap = max(_MIN_PAGE, config.X_MAX_TWEETS_PER_ACCOUNT)
        exclude = (source.config or {}).get("exclude", config.X_DEFAULT_EXCLUDE)

        try:
            async with httpx.AsyncClient(
                timeout=config.X_FETCH_TIMEOUT, headers=_auth_headers()
            ) as client:
                user_id = (source.config or {}).get("user_id")
                if not user_id:
                    user_id = await _resolve_one(client, handle)
                    if user_id:
                        logger.info(
                            "X adapter: resolved @%s on the fly — run "
                            "`scripts/setup_x_sources.py --resolve` to cache its id",
                            handle,
                        )
                if not user_id:
                    return []

                items = await self._fetch_timeline(client, user_id, handle, since, cap, exclude)
        except Exception as exc:  # defensive: never let one account break the run
            logger.warning("X fetch failed for %s (@%s): %s", source.key, handle, exc_text(exc))
            return []

        result = filter_since(items, since)
        _log_cost(handle, result)
        return result

    async def _fetch_timeline(
        self,
        client: httpx.AsyncClient,
        user_id: str,
        handle: str,
        since: datetime | None,
        cap: int,
        exclude: str,
    ) -> list[RawItem]:
        params: dict[str, str | int] = {
            "max_results": min(_MAX_PAGE, cap),
            "tweet.fields": _TWEET_FIELDS,
        }
        if _timeline_media["ok"]:
            params.update(_TIMELINE_MEDIA_PARAMS)
        if exclude:
            params["exclude"] = exclude
        if since is not None:
            # RFC-3339 UTC 'Z'; start_time bounds the read to the window. The URL
            # dedup in ingest drops any boundary tweet we already stored. to_utc()
            # first, so a naive (SQLite-roundtripped) cursor isn't read as LOCAL
            # time by astimezone() and skew the window.
            params["start_time"] = (
                to_utc(since).strftime("%Y-%m-%dT%H:%M:%SZ")
            )

        collected: list[RawItem] = []
        token: str | None = None
        # Paginate until we hit the per-account cap or run out of pages. Stop once
        # we're within a page-minimum of the cap rather than fetching a forced
        # _MIN_PAGE page and trimming it — that would pay for posts we then discard.
        while cap - len(collected) >= _MIN_PAGE:
            page_params = dict(params)
            page_params["max_results"] = min(_MAX_PAGE, cap - len(collected))
            if token:
                page_params["pagination_token"] = token
            resp = await _timeline_page(client, user_id, page_params)
            payload = resp.json()
            collected.extend(parse_tweets(payload, handle))
            token = (payload.get("meta") or {}).get("next_token")
            if not token or not (payload.get("data")):
                break
        else:
            # The loop ran out of cap with a next page still on offer. Pages
            # come newest-first, so what we did not read is the OLDEST of the
            # window — and ingest then moves the cursor past it for good. Say
            # so where the reviewer reads it (2026-11: the busiest account
            # hit a cap of 50 on 8 mornings in 14 with nothing logged). A
            # first read has no last run to have lost posts since: there the
            # cap is the intended bound, not a loss. ingest hands a first
            # read a lookback instant, not None, so ask it (is_first_read);
            # ``since is None`` covers a direct call with no window at all.
            if since is not None and not is_first_read():
                _note_capped(handle, cap)
        return collected[:cap]
