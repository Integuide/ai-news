"""Render an Issue to a multipart (text + HTML) email and send it to subscribers.

The digest is a "Top Story" lead item set apart above an "Other News" list,
each item a ``Headline — Source`` line over a short blurb. The **HTML part**
makes each headline a real hyperlink so no bare URL appears in the visible
text; the **plain-text part** is the faithful fallback (same content, URL on
its own line) for clients that prefer it. Reuses
``integuide.email.MailgunClient`` for delivery (which logs instead of sending
when Mailgun isn't configured — our dev fallback). Every send carries a
per-subscriber one-click unsubscribe link and a line saying the digest is
assembled and edited by AI (``AI_CAVEAT``).
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, timezone
from html import escape
from urllib.parse import urlencode, urlparse

from sqlalchemy import select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ai_news import config
from ai_news.audio.feed import LISTEN_PATH
from ai_news.models import Issue, Item, Subscriber, SubscriberList, SubscriberStatus
from ai_news.monitoring import delivery_failed
from ai_news.sources.x import X_NAME_KEY, clean_display_name
from ai_news.sources.x_seed import seeded_name
from integuide.privacy import mask_email
from ai_news.restore_hold import refuse_while_held

logger = logging.getLogger(__name__)

# The disclaimer on every edition, in the maintainer's words
# (2026-11-24): "Integuide AI News is assembled and edited by AI", first for the
# email footer (dropping "please verify against the linked sources before
# relying on them."), then "everywhere that makes sense to": the email, the
# edition and home pages, the feed, the JSON API, the MCP edition text, the
# site footer and the podcast's written notes. The podcast's voice says it
# too, as the opening of audio/models.SPOKEN_DISCLOSURE
# (2026-11-25); tests/test_audio.py fails if the two drift apart.
AI_CAVEAT = "Integuide AI News is assembled and edited by AI."

# His words too (same card): "Need to reach the editor? Just reply to this
# email -- we read every reply". His "--" is written as a spaced em dash, as
# the email's other copy writes one. Also the welcome email's line
# (server/routes.py).
REPLY_WELCOME = "Need to reach the editor? Just reply to this email — we read every reply."

# The footer's line to the podcast, in the maintainer's words
# (2026-11-23): "Prefer to listen? Try the podcast version here." Only once the
# audio edition is public (config.AUDIO_PUBLIC), like every other link to it.
# "here" links the Listen page, which has the newest episode and the apps.
PODCAST_LINE_LEAD = "Prefer to listen? Try the podcast version"

# The public copy of the code, in the maintainer's words (2026-12-17):
# "Integuide AI News is open source, view the repo on github", with GitHub's
# own capital. A digest reader meets it once, in this footer, under the AI
# caveat; the site has it in both footers (templates.OPEN_SOURCE_FOOTER_HTML in
# page_shell, and server/static/index.html's copy of it).
OPEN_SOURCE_URL = "https://github.com/Integuide/ai-news"
OPEN_SOURCE_LEAD = "Integuide AI News is open source,"
OPEN_SOURCE_LINK_TEXT = "view the repo on GitHub"


def _podcast_url() -> str | None:
    return f"{config.APP_BASE_URL}{LISTEN_PATH}" if config.AUDIO_PUBLIC else None


class DigestDeliveryError(RuntimeError):
    """Every delivery in a broadcast failed; the issue was NOT marked sent.

    Raised instead of returning 0 so a scheduled run exits non-zero — the
    failure heartbeat pings and ``OnFailure=ainews-alert@%n`` emails the
    maintainer — and the issue keeps its pre-send status, so the next
    ``--finalize`` (or an admin send) simply retries. Without this, a Mailgun
    outage at send time would mark the issue SENT with zero deliveries: every
    monitoring signal green, no digest in any inbox, and no retry possible
    without DB surgery.
    """


class DuplicateEditionError(RuntimeError):
    """Another edition for this ``run_date`` is already live (IN_REVIEW or SENT).

    ``ux_issues_live_run_date`` (migration 0035) allows one live edition per
    run_date. Each write that would make a second one live — the send claim on
    an ASSEMBLED issue, ``send_preview``'s IN_REVIEW write — checks first and
    raises this naming the live row, with nothing emailed and the row as it
    was; a concurrent writer that gets past the check meets the index, whose
    IntegrityError is re-raised as this too (the transaction is then aborted
    and the caller's rollback discards it). Loud on purpose: the run exits
    non-zero with a sentence an operator can act on, not an IntegrityError
    from inside a commit (2026-11-07 audit, ISSUE-9).
    """


async def live_edition(
    session: AsyncSession, run_date: date, *, exclude: Issue | None = None
) -> Issue | None:
    """The IN_REVIEW or SENT issue for ``run_date``, if any (SENT first).

    The one reading of "this day already has an edition", shared by every
    guard in front of a write the unique index would refuse.
    """
    from ai_news.models import IssueStatus

    stmt = select(Issue).where(
        Issue.run_date == run_date,
        Issue.status.in_([IssueStatus.IN_REVIEW, IssueStatus.SENT]),
    )
    if exclude is not None:
        stmt = stmt.where(Issue.id != exclude.id)
    rows = (await session.execute(stmt.order_by(Issue.created_at))).scalars().all()
    return next((r for r in rows if r.status == IssueStatus.SENT), rows[0] if rows else None)


async def refuse_if_day_is_live(session: AsyncSession, issue: Issue, what: str) -> None:
    """Raise :class:`DuplicateEditionError` if ``issue``'s day already has
    another live edition — call it before the write that would add a second."""
    live = await live_edition(session, issue.run_date, exclude=issue)
    if live is not None:
        raise duplicate_edition_error(issue, what, live)


def duplicate_edition_error(
    issue: Issue, what: str, live: Issue | None = None
) -> DuplicateEditionError:
    """The refusal for ``issue``, naming the live row when it is known (it
    isn't after an IntegrityError: the aborted transaction can't be read)."""
    held = f" ({live.status}, issue {live.id})" if live is not None else ""
    logger.error(
        "Refused %s for issue %s: another edition for %s is already live%s",
        what, issue.id, issue.run_date, held,
    )
    return DuplicateEditionError(
        f"Another edition for {issue.run_date} is already live{held} — refused "
        f"{what} for issue {issue.id}; nothing was sent"
    )


# The synthetic token for a maintainer test send with no matching subscriber
# (see _override_recipients) — such sends get no List-Unsubscribe headers.
PREVIEW_TOKEN = "preview"


def unsubscribe_url(token: str) -> str:
    return f"{config.APP_BASE_URL}/unsubscribe?" + urlencode({"token": token})


def confirm_url(token: str) -> str:
    """The /confirm link: confirm-to-return, risk-gated signups, reconfirmation."""
    return f"{config.APP_BASE_URL}/confirm?" + urlencode({"token": token})


def _signup_host() -> str:
    """The bare host shown in the 'subscribe' CTA — e.g. ``news.integuide.com``.

    Derived from ``APP_BASE_URL`` (so dev/staging point at themselves; in
    production it's news.integuide.com), scheme stripped for clean display.
    Falls back to the full URL if it can't be parsed.
    """
    return urlparse(config.APP_BASE_URL).netloc or config.APP_BASE_URL


def _short_author(author: str) -> str:
    """A compact byline: a single name verbatim, a coauthor list as "X et al.".

    Forum feeds can carry a long comma-joined author list (one such >300-char
    list once crashed ingest), so we never render the whole roster — the first
    author plus "et al." is enough credit for a one-line headline suffix.
    """
    author = author.strip()
    parts = [p.strip() for p in re.split(r",|;|\band\b|&", author) if p.strip()]
    if len(parts) > 1:
        return f"{parts[0]} et al."
    return author[:80]


# Display names for well-known linked sites — the "via <Site>" tail of the
# attribution line. Anything unmapped falls back to the feed/label name when it
# plainly names the same site, else the bare hostname ("qwenlm.github.io") —
# honest about where the link actually goes.
_SITE_NAMES = {
    "arxiv.org": "arXiv",
    "lesswrong.com": "LessWrong",
    "alignmentforum.org": "Alignment Forum",
    "x.com": "X",
    "twitter.com": "X",
    "news.ycombinator.com": "Hacker News",
    "manifold.markets": "Manifold Markets",
    "huggingface.co": "Hugging Face",
    "github.com": "GitHub",
    "youtube.com": "YouTube",
    "youtu.be": "YouTube",
    "reddit.com": "Reddit",
    "openreview.net": "OpenReview",
}


def _norm_name(s: str | None) -> str:
    """Loose-identity form for comparing names ("Alibaba Qwen" ≈ "alibaba-qwen")."""
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def _item_host(url: str | None) -> str:
    try:
        host = urlparse((url or "").strip()).hostname or ""
    except ValueError:
        host = ""
    return host.lower().removeprefix("www.")


def _site_display(item: Item) -> str:
    """The site the item actually links to, as a display name.

    Mapped names for well-known sites; otherwise prefer a human name we already
    have (feed name, affiliation, source_label) when it plainly names this
    domain (so an Anthropic blog post shows "Anthropic", not "anthropic.com"),
    else the bare hostname. No URL at all → the feed/label name.
    """
    host = _item_host(item.url)
    if not host:
        return item.effective_source_name or "web"
    if host in _SITE_NAMES:
        return _SITE_NAMES[host]
    for domain, name in _SITE_NAMES.items():
        if host.endswith("." + domain):
            return name
    # "anthropic" from anthropic.com / news.anthropic.com; "github" from
    # qwenlm.github.io (which correctly won't match "Alibaba Qwen" below).
    # Multi-part public suffixes (bbc.co.uk, csiro.com.au) step one label
    # further in — "co"/"com" would spuriously containment-match many names.
    parts = host.split(".")
    label = parts[-2] if len(parts) >= 2 else host
    if label in {"co", "com", "org", "net", "gov", "ac", "edu"} and len(parts) >= 3:
        label = parts[-3]
    feed_name = item.source.name if item.source is not None else None
    for cand in (feed_name, getattr(item, "author_affiliation", None), item.source_label):
        if not (cand and label):
            continue
        # Substring containment only for labels long enough to be distinctive —
        # a short label ("e", "ft") matches almost any name by accident, so it
        # must equal the whole normalised name instead.
        norm = _norm_name(cand)
        if (label in norm) if len(label) >= 3 else (label == norm):
            return cand.strip()
    return host


_X_HANDLE_RE = re.compile(r"@([A-Za-z0-9_]{1,15})")


def x_author_name(item: Item) -> str:
    """The display name of the X account an X post's ``@handle`` byline names,
    cleaned for print, or "" when we hold none (or the item is not one).

    Facts only, ours first: the Source row that polls that handle ("<Name>
    (X)", so a followed account reads the same on every path), else the name
    we seeded the handle with (``x_seed.seeded_name``: a post that reached us
    by a tip, a reply or a scout, and a stored card, which has no row), else
    the X API's ``user.name`` stored at lookup (``x.X_NAME_KEY``). Never a
    model-written ``source_label`` / ``author_affiliation``, and never the
    handle in the URL (any handle in a status URL redirects to the post).
    """
    m = _X_HANDLE_RE.fullmatch((item.author or "").strip())
    if m is None or _site_display(item) != _SITE_NAMES["x.com"]:
        return ""
    handle = m.group(1).lower()
    name = None
    src = item.source
    if (src is not None and src.type == "x"
            and str((src.config or {}).get("handle") or "").lower() == handle):
        name = re.sub(r"\s*\(X\)\s*$", "", src.name or "")
    name = name or seeded_name(handle) or (item.engagement or {}).get(X_NAME_KEY)
    return clean_display_name(name)


def _fmt_source(item: Item) -> str:
    """The headline's attribution suffix: ``Author, Affiliation via Site``.

    ``Site`` is the website the headline actually links to (see
    :func:`_site_display`); ``Author`` is the item's byline when we have one
    (compacted — "First et al." for coauthor lists); ``Affiliation`` is the
    authors' organisation (scorer-extracted ``author_affiliation``, else the
    ``source_label`` a scout/editor named). Missing parts simply drop out:
    "Username via LessWrong", "Grace et al., UK AISI via arXiv", or just
    "Anthropic". Parts that merely repeat the site (or each other) are deduped
    so "Reuters via Reuters" never renders, and an affiliation's trailing site
    marker ("Rob Wiblin (X)", "Epoch AI on X") is dropped ahead of "via X".

    An X post's author is the account's display name AND its handle, "Rob
    Wiblin (@robertwiblin) via X", wherever :func:`x_author_name` holds the
    name; the name alone when it is the handle once normalised ("OpenAI via
    X"); the handle alone, as before, when we hold no name.

    No relevance score here — that's internal scoring machinery, not
    reader-facing copy. The containment check stops a redundant bare-site
    suffix when the headline itself names the platform (Manifold swing titles
    end "... on Manifold Markets"). Word-bounded, not a bare substring — a
    source named "Sequent" must not vanish because a title says "subsequent".
    """
    site = _site_display(item)
    author = _short_author(item.author) if item.author else ""
    affil = (getattr(item, "author_affiliation", None) or item.source_label or "").strip()

    ns = _norm_name(site)
    if affil and site:
        # A trailing marker that only names the linked site says nothing the
        # "via <Site>" tail doesn't: every X source is seeded "<Name> (X)" and
        # scouts write "<Name> on X", which read "@robertwiblin, Rob Wiblin (X)
        # via X" on a third of the X cards until 2026-11-11. So does a bare
        # hostname of that site ("twitter.com via X"). Both are matched on the
        # site itself, not on length-gated containment, because "X" is too
        # short for the dedup below; the marker needs a space before it, so a
        # name like "f(x)" keeps its bracket.
        affil = re.sub(
            rf"(?:^|\s+)(?:\(\s*{re.escape(site)}\s*\)|on\s+{re.escape(site)})\s*$",
            "", affil, flags=re.IGNORECASE,
        )
        if _SITE_NAMES.get(affil.lower().removeprefix("www.")) == site:
            affil = ""
    if affil:
        nf = _norm_name(affil)
        # The affiliation IS the site (or vice versa) — "Reuters via Reuters".
        # Containment is length-gated like the author/affiliation check below:
        # the mapped site "X" normalises to one char, and ungated `ns in nf`
        # would silently drop any affiliation containing that letter ("xAI",
        # "Vox") from every tweet's attribution.
        if not nf or nf == ns or (min(len(ns), len(nf)) >= 3 and (nf in ns or ns in nf)):
            affil = ""
    if author:
        na = _norm_name(author)
        name = x_author_name(item)
        nn = _norm_name(name)
        if affil:
            nf = _norm_name(affil)
            # Byline and affiliation are the same name (containment covers
            # "@sama" vs "Sam Altman"; length-gated so a short name can't
            # swallow a distinct org by accident). An X account's display
            # name is the byline too: "Rob Wiblin (@robertwiblin), Rob Wiblin".
            if any(n == nf or (min(len(n), len(nf)) >= 4 and (n in nf or nf in n))
                   for n in (na, nn) if n):
                affil = ""
        if not na or na == ns or (ns and na in ns):
            author = ""  # the "byline" just names the site
        elif name:
            # Name AND handle; a name that is the handle is printed once.
            author = name if nn == na else f"{name} ({author})"

    left = ", ".join(p for p in (author, affil) if p)
    if not left:
        if site and re.search(rf"\b{re.escape(site)}\b", item.title or "", re.IGNORECASE):
            return ""
        return site
    return f"{left} via {site}" if site else left


def _headline(item: Item) -> str:
    """``Headline [Recommended] — Source`` (source omitted when the title names it).

    The ``[Recommended]`` label is the plain-text signal for the editor's
    recommended-reading flag (the HTML part renders it as a **bold** headline
    instead — see :func:`_item_html`); ``getattr`` keeps a detached/transient
    Item without the attribute safe.
    """
    src = _fmt_source(item)
    title = item.title or ""
    if getattr(item, "recommended", False):
        title = f"{title} [Recommended]"
    return f"{title} — {src}" if src else title


def _item_block(item: Item, *, lead: str, indent: str) -> list[str]:
    """One item's plain-text lines: ``Headline — Source`` (with an optional
    leading marker like ``"2. "``), URL, blurb. Trailing blank line for spacing.

    The URL line exists only in this text part — the HTML part links the
    headline instead of showing the URL.
    """
    lines = [f"{lead}{_headline(item)}", f"{indent}{item.url}"]
    if item.blurb:
        lines.append(f"{indent}{_blurb_text(item)}")
    lines.append("")
    return lines


# --- Check-ins: the retrospective "N Days On" sections ------------------------
#
# Stored on Issue.checkins (see pipeline/checkin.py): for each configured
# lookback that resolved to a past sent edition, a per-story "what has happened
# since" list (entry key "items": [{"title", "url", "update", "links"}], in the
# old edition's printed order) plus a link back to that edition on the public
# archive. Editions sent before 2026-07-29 carry the legacy single-blob shape
# instead ("text" + edition-level "links") — every renderer supports both.
# Rendered after the news and before Claude's Vibes — they're news context, not
# closing colour. Shared helpers (the archive page imports these) so all three
# surfaces stay identical.


def _issue_checkins(issue: Issue) -> list[dict]:
    """The issue's renderable check-ins: entries with per-story updates (new
    shape) or non-empty prose (legacy blob)."""
    raw = getattr(issue, "checkins", None)
    if not isinstance(raw, list):
        return []
    return [
        c for c in raw
        if isinstance(c, dict) and (_checkin_items(c) or (c.get("text") or "").strip())
    ]


def _checkin_items(c: dict) -> list[dict]:
    """The entry's per-story updates (new shape; [] for a legacy entry).

    An update-less story is kept only when it is explicitly quiet
    (``significant: false`` — its rendering is just the linked headline, so
    it needs no prose); otherwise the update text is required. A story whose
    stored URL fails the http(s) allowlist still renders, just with an
    unlinked title (the URL check happens at render via
    ``_href``/``_safe_url``, like every stored link)."""
    return [
        ci for ci in (c.get("items") or [])
        if isinstance(ci, dict)
        and ((ci.get("update") or "").strip() or ci.get("significant") is False)
    ]


# One prefix + label accessor for every surface: the HTML email and the
# archive page build the heading with a link embedded over the label, so they
# can't use the joined _checkin_heading — but they must not drift from it.
CHECKIN_HEADING_PREFIX = "Check in — "

# The two sub-headings that split a check-in section by the writer's per-story
# "significant" flag (2026-08-07, from reader feedback): stories with a real
# development render in full, quiet ones collapse to a tight list of linked
# headlines — "nothing happened" is itself news, just not worth reading prose
# about. Shared constants so the three surfaces (and tests) can't drift.
CHECKIN_SIGNIFICANT_HEADING = "Significant updates"
CHECKIN_QUIET_HEADING = "No significant updates"


def _checkin_significant(ci: dict) -> bool:
    """Whether a story's update is worth the reader's time.

    Only an explicit stored ``False`` demotes a story to the tight
    headline-only list — an absent flag (editions written before the flag
    existed, or a writer that omitted it) keeps the full rendering, so the
    safe failure mode is showing prose, never hiding it."""
    return ci.get("significant") is not False


def _split_checkin_items(c: dict) -> tuple[list[dict], list[dict]]:
    """The entry's per-story updates split into (significant, quiet).

    Significant stories render first with their full what-happened-since
    notes; quiet ones follow as headline links only (their stored ``update``
    stays reviewer/retro-visible but is never rendered to readers). The split
    deliberately reorders relative to the old edition's printed order — the
    whole point is putting the readable part on top."""
    items = _checkin_items(c)
    return (
        [ci for ci in items if _checkin_significant(ci)],
        [ci for ci in items if not _checkin_significant(ci)],
    )


def _checkin_label(c: dict) -> str:
    return c.get("label") or "Looking back"


def _checkin_story_title(ci: dict) -> str:
    """A check-in story's display title: the snapshotted headline, else its
    URL (so a story is never a blank line). Raw text — callers escape it for
    HTML; shared by every surface so the fallback can't drift."""
    return (ci.get("title") or "").strip() or (ci.get("url") or "")


def _checkin_heading(c: dict) -> str:
    return f"{CHECKIN_HEADING_PREFIX}{_checkin_label(c)}"


def _checkin_edition_date(c: dict) -> str:
    """The target edition's date, human-formatted ("3 Jun 2026") when parseable."""
    raw = (c.get("target_run_date") or "").strip()
    try:
        d = date.fromisoformat(raw)
        return f"{d.day} {d.strftime('%b %Y')}"
    except ValueError:
        return raw


def _checkin_archive_url(c: dict) -> str | None:
    """The absolute URL of the target edition's public archive page (ours —
    built from APP_BASE_URL + the stored issue id, never model text)."""
    tid = (c.get("target_issue_id") or "").strip()
    return f"{config.APP_BASE_URL}/archive/{tid}" if tid else None


def _checkin_links(c: dict) -> list[dict]:
    """The follow-up links, re-filtered through the http(s) allowlist.

    Works on a per-story item dict (new shape) or a legacy entry (edition-level
    "links") — both hold the same ``[{"title", "url"}]`` list. They were
    validated at parse time (provider._parse_checkin_links), but the stored
    JSON is re-checked at render as defense-in-depth, like every other surface
    that turns stored data into an href.

    This is the FULL list, including the links the note carries inline — which
    is what the plain-text email wants (it can't embed a link, so it prints
    every source as a trailing reference). HTML surfaces render the inline ones
    in the prose and trail only the rest: see :func:`_checkin_trailing_links`."""
    out = []
    for lk in c.get("links") or []:
        if isinstance(lk, dict) and _href(lk.get("url")):
            out.append(lk)
    return out


def _is_inline_url(url) -> bool:
    """The shape guarantee an inline check-in link must still hold at use.

    ``provider._INLINE_LINK_RE`` can only ever capture a URL with no
    whitespace and no ``<``/``>``, and the revise prompt relies on exactly
    that to interpolate one into a TRUSTED, unfenced region. ``spans`` lives
    in a schemaless JSON column, though, so the invariant is re-asserted here
    — the one gate every surface reads spans through — rather than trusting
    that the parser stays the only writer. A URL failing it renders as plain
    words (``_href`` alone is a scheme prefix check; it would pass a URL with
    an angle bracket in it)."""
    return (
        isinstance(url, str)
        and not any(c.isspace() for c in url)
        and "<" not in url
        and ">" not in url
    )


def _checkin_update_spans(ci: dict) -> list[dict]:
    """One story's what-happened-since note as renderable runs of text.

    ``[{"t": text, "u": url|None}, …]`` — the writer places follow-up links on
    the words they belong to ("confirmed *the FT's account* — Altman pitched…")
    rather than in a trailing reference list, and
    ``provider._split_inline_links`` stores the note pre-split, so rendering
    stays a pure read: no markup parsing on any surface, and no stored URL
    reaching an ``href`` unchecked (the allowlist runs here too).

    Falls back to one unlinked run holding the plain ``update`` — for a note
    with no inline link, a legacy edition, and for spans that don't reconstruct
    the stored text (which would mean they're stale: ``update`` is canonical,
    it's what the text email prints and what the prompts show back)."""
    plain = (ci.get("update") or "").strip()
    raw = ci.get("spans")
    if not isinstance(raw, list) or not raw:
        return [{"t": plain}]
    spans: list[dict] = []
    for sp in raw:
        if not isinstance(sp, dict) or not isinstance(sp.get("t"), str) or not sp["t"]:
            continue
        url = _href(sp.get("u")) if _is_inline_url(sp.get("u")) else None
        spans.append({"t": sp["t"], "u": url} if url else {"t": sp["t"]})
    if "".join(s["t"] for s in spans).strip() != plain:
        return [{"t": plain}]
    return spans


def _checkin_trailing_links(ci: dict) -> list[dict]:
    """The story's follow-up links that are NOT already inline in the note.

    Usually empty — inline is the default now — but a link the writer (or a
    reviewer's patch) couldn't place naturally in the sentence still gets a
    trailing reference on the HTML surfaces, and every legacy entry's whole
    list rides through here unchanged."""
    inline = {s["u"] for s in _checkin_update_spans(ci) if s.get("u")}
    return [lk for lk in _checkin_links(ci) if lk["url"] not in inline]


def checkin_update_markdown(ci: dict) -> str:
    """A check-in note with its inline links written back as ``[words](url)``.

    The inverse of ``provider._split_inline_links`` (change the syntax in one
    and mirror it here), for the one surface that needs the markup back: the
    revise prompt, where the editor has to SEE where each link is anchored to
    preserve or move it when rewriting the note. Only urls that still hold the
    parser's shape guarantee are written back as links — ``_checkin_update_spans``
    has already demoted the rest to plain words, which is what keeps the
    unfenced interpolation safe."""
    return "".join(
        f'[{sp["t"]}]({sp["u"]})' if sp.get("u") else sp["t"]
        for sp in _checkin_update_spans(ci)
    )


def checkin_update_html(ci: dict, *, link_style: str = "", link_attrs: str = "") -> str:
    """A check-in note as escaped HTML with its inline links hyperlinked.

    Shared by both HTML surfaces (email + archive) so they can't drift; the
    email passes its inline ``link_style``, the archive styles links via CSS.
    ``link_attrs`` is extra markup for each anchor, and is emitted **verbatim**
    — it is for a caller's own constant (the web surfaces pass
    ``templates._NEW_TAB``), never for anything model- or reader-derived.
    """
    style = f' style="{escape(link_style, quote=True)}"' if link_style else ""
    out = []
    for sp in _checkin_update_spans(ci):
        text = escape(sp["t"])
        out.append(
            f'<a href="{escape(sp["u"], quote=True)}"{style}{link_attrs}>{text}</a>'
            if sp.get("u") else text
        )
    return "".join(out)


# --- Blurb inline links --------------------------------------------------------
#
# A news item's blurb may carry supplementary inline links (2026-08-12 — the
# editor tried it with raw markdown; now it's a real channel). Storage mirrors
# the check-in note contract exactly — ``Item.blurb`` is the canonical plain
# text, ``Item.blurb_spans`` the pre-split ``[{"t", "u"?}]`` runs — so these
# helpers just adapt an Item onto the check-in span machinery above (one
# validator, one escape path, one markdown inverse; the two formats can't
# drift).


def _blurb_entry(item) -> dict:
    """An Item's blurb as a check-in-shaped ``{"update", "spans"}`` entry.

    One deliberate impurity: a span-less blurb that still carries
    link-shaped ``](`` markup is split HERE, at render — the backstop for
    rows written before the parse-time split existed (the 2026-08-12
    incident edition is SENT, so no revise pass will ever re-parse it; the
    migration deliberately has no backfill). The gate keeps every ordinary
    stored blurb byte-identical — only markup-carrying legacy rows take the
    parse (and its whitespace collapse / clamp).
    """
    blurb = (getattr(item, "blurb", None) or "").strip()
    spans = getattr(item, "blurb_spans", None) or []
    if not spans and "](" in blurb:
        from ai_news.llm.provider import _parse_blurb  # lazy: no import cycle
        blurb, spans = _parse_blurb(blurb)
    return {"update": blurb, "spans": spans}


def _blurb_text(item) -> str:
    """The blurb for the plain-text email: anchor words with each inline
    link's URL in parentheses right after them ("posted a year-by-year
    breakdown (https://…) — …"), so a text-part reader still gets the source
    (the check-in text surface trails references instead; a one-paragraph
    blurb reads better with the URL kept local)."""
    return "".join(
        f"{sp['t']} ({sp['u']})" if sp.get("u") else sp["t"]
        for sp in _checkin_update_spans(_blurb_entry(item))
    )


def blurb_html(item, *, link_style: str = "", link_attrs: str = "") -> str:
    """The blurb as escaped HTML with its inline links hyperlinked — shared by
    the HTML email and (via ``server/templates.py``) both web surfaces; same
    ``link_style``/``link_attrs`` contract as :func:`checkin_update_html`."""
    return checkin_update_html(
        _blurb_entry(item), link_style=link_style, link_attrs=link_attrs
    )


def blurb_markdown(item) -> str:
    """The blurb with its inline links written back as ``[words](url)`` — for
    the revise prompt, which must show the editor where each link is anchored
    (same rules as :func:`checkin_update_markdown`: only urls still holding
    the parser's shape guarantee are written back, keeping the unfenced
    interpolation safe)."""
    return checkin_update_markdown(_blurb_entry(item))


# --- Closing sections: Claude's Vibes (+ the legacy Lighter Side) -------------
#
# Claude's Vibes is written by its own call once the edition is final
# (pipeline/vibes.py) and stored on the Issue — ``vibes`` the canonical plain
# text, ``vibes_spans`` its inline links pre-split per paragraph (the blurb
# contract); it renders across every surface — email text + HTML, and the
# public archive — so the splitting/building helpers live here and the
# archive imports them.
# The Lighter Side was dropped 2026-08-08: nothing writes ``Issue.lighter_side``
# anymore, but the render helpers below stay so already-sent editions keep
# their closing note on the archive (the ``Issue.intro`` precedent).


def _vibes_paragraphs(vibes: str | None) -> list[str]:
    """Split Claude's-Vibes text into clean paragraphs (blank-line separated).

    Shared by every render surface so paragraph-splitting stays identical:
    blank lines delimit paragraphs (stanzas); internal single newlines are
    PRESERVED — the column may be a poem, and collapsing its line breaks to
    spaces flattens it to run-on prose. Interior lines keep their LEADING
    whitespace too (deliberate: verse indentation), only trailing whitespace
    is stripped per line. Text surfaces emit them verbatim; HTML surfaces
    render them as ``<br>`` (see ``vibes_html_paragraphs``). Also the split
    ``provider._parse_vibes`` stores ``Issue.vibes_spans`` against — one run
    list per paragraph returned here. Returns ``[]`` for empty/whitespace.
    """
    out: list[str] = []
    for para in re.split(r"\n\s*\n", (vibes or "").strip()):
        para = "\n".join(ln.rstrip() for ln in para.split("\n")).strip()
        if para:
            out.append(para)
    return out


def _vibes_entries(issue) -> list[dict]:
    """The column's paragraphs as check-in-shaped ``{"update", "spans"}``
    entries, so its links render through the one validated span path.

    ``Issue.vibes`` (canonical) is split by ``_vibes_paragraphs``; each
    paragraph is paired with its stored run list from ``Issue.vibes_spans``
    only when the two line up paragraph for paragraph, and
    ``_checkin_update_spans`` then re-checks that the runs reconstruct the
    text — on any disagreement (a legacy row, a hand-edited column) the
    paragraph renders as its plain words, never as stale links."""
    paras = _vibes_paragraphs(getattr(issue, "vibes", None))
    stored = getattr(issue, "vibes_spans", None)
    if not isinstance(stored, list) or len(stored) != len(paras):
        stored = [None] * len(paras)
    return [{"update": p, "spans": sp} for p, sp in zip(paras, stored)]


def vibes_text_paragraphs(issue) -> list[str]:
    """The column for the plain-text email: stanza newlines verbatim, each
    inline link's URL in parentheses right after its words (the blurb's
    text-surface convention)."""
    return [
        "".join(f"{sp['t']} ({sp['u']})" if sp.get("u") else sp["t"]
                for sp in _checkin_update_spans(e))
        for e in _vibes_entries(issue)
    ]


def vibes_html_paragraphs(issue, *, link_style: str = "", link_attrs: str = "") -> list[str]:
    """The column as escaped HTML, one string per paragraph: inline links
    hyperlinked (same ``link_style``/``link_attrs`` contract as
    :func:`checkin_update_html`) and stanza newlines kept as ``<br>`` — safe
    after escaping, since a span url can hold no whitespace
    (``_is_inline_url``). Shared by the HTML email and the archive page."""
    return [
        checkin_update_html(e, link_style=link_style, link_attrs=link_attrs)
        .replace("\n", "<br>")
        for e in _vibes_entries(issue)
    ]


def vibes_markdown(issue) -> str:
    """The column with its inline links written back as ``[words](url)`` —
    for the revise prompt's CURRENT CLAUDE'S VIBES block, so the editor sees
    where each link sits and can keep it (the ``checkin_update_markdown``
    rules: only urls holding the parser's shape guarantee are re-emitted)."""
    return "\n\n".join(checkin_update_markdown(e) for e in _vibes_entries(issue))


# A line an author quoted someone else on, by the email/markdown convention:
# ">" (optional space) then a letter, an opening quote mark or an @handle —
# "> Matt: Literal faxes." / ">Ezra: …" / '> "No. Not close."' / "> @ezra …"
# (a transcript's lines, #676 review). ">1" or "> 50%" (a digit or symbol
# next) is a comparison and stays literal.
_NESTED_LINE_RE = re.compile(r"^>\s*(?=[^\W\d_]|[\"\u201c\u2018'@])")


# The line a card puts over the words it shows from its post's picture.
IMAGE_TEXT_LABEL = "Text in the image:"


def card_image_text(qt: dict) -> str:
    """The words a Quick-Take card shows from its post's picture, or "" (most
    cards; every card before 2026-12-19). Written only by
    ``assemble._attach_quick_takes``, which holds them to a picture the
    editor was shown itself; every surface reads them through here and
    draws them under the post's own words, after ``IMAGE_TEXT_LABEL``."""
    text = qt.get("image_text") if isinstance(qt, dict) else None
    return text.strip() if isinstance(text, str) else ""


def quote_html(text: str, *, p_attr: str = "", p_last_attr: str | None = None,
               nested_attr: str = "", nested_last_attr: str | None = None) -> str:
    """The HTML body of ONE Quick-Take quote, shared by the email card and the
    web card so a post is laid out identically on both.

    A blank-line run in the stored quote is a paragraph → its own ``<p>`` (the
    surface gives it a small margin, so a multi-paragraph post reads as one
    take rather than three — ``<br><br>`` gave each paragraph a full blank
    line, the same gap that separated one take from the next; 2026-09-22
    readers said they couldn't tell where a take ended). A single break stays
    a ``<br>``, and an indented line keeps its indent. A chevron-led line —
    the author quoting someone, see ``_NESTED_LINE_RE`` — is rendered nested (``nested_attr``) with the
    chevron dropped; the text part keeps the author's ``>``. A run of
    consecutive nested lines, across paragraph breaks too, is ONE nested
    block with ``<br>`` between its lines (one continuous rule, not a rule
    per line), and every block is a ``<p>`` — never a ``display:block``
    span, which Outlook's Word engine ignores and would run a transcript's
    lines together with their chevrons already gone (#676 review). Curly
    quote marks wrap the whole passage, inside the first and last line.
    Every span is escaped first. ``p_attr``/``p_last_attr``/``nested_attr``/
    ``nested_last_attr`` are attribute strings (``' style="…"'`` for email,
    ``' class="…"'`` for the web) — the caller styles, this function only
    structures. The ``*_last_attr`` pair is the closing block's (the email
    card zeroes its bottom margin there — a transcript that ends on a quoted
    line closes on a nested block, #677 review); the web needs neither, its
    stylesheet has ``:last-child``. ``""`` for an empty quote.
    """
    if p_last_attr is None:
        p_last_attr = p_attr
    if nested_last_attr is None:
        nested_last_attr = nested_attr
    # Blocks: [nested?, [escaped lines]] — a plain run breaks at a paragraph
    # boundary, a nested run absorbs every nested line that follows it.
    blocks: list[list] = []
    for para in re.split(r"\n\s*\n", (text or "").strip()):
        first_in_para = True
        for ln in para.split("\n"):
            indent = len(ln) - len(ln.lstrip())
            ln = ln.strip()
            if not ln:
                continue
            m = _NESTED_LINE_RE.match(ln)
            nested = m is not None
            txt = escape(ln[m.end():].strip()) if nested else escape(ln)
            # An indented line (a list's sub-item, as ``_clean_lines`` keeps
            # it) keeps its indent: one &nbsp; per space, the only indent
            # every mail client honours.
            txt = "&nbsp;" * indent + txt
            if blocks and blocks[-1][0] == nested and (nested or not first_in_para):
                blocks[-1][1].append(txt)
            else:
                blocks.append([nested, [txt]])
            first_in_para = False
    if not blocks:
        return ""
    blocks[0][1][0] = "\u201c" + blocks[0][1][0]
    blocks[-1][1][-1] = blocks[-1][1][-1] + "\u201d"
    out: list[str] = []
    for i, (nested, lines) in enumerate(blocks):
        last = i == len(blocks) - 1
        if nested:
            attr = nested_last_attr if last else nested_attr
        else:
            attr = p_last_attr if last else p_attr
        out.append(f"<p{attr}>{'<br>'.join(lines)}</p>")
    return "".join(out)


def _has_lighter_side(issue: Issue) -> bool:
    """True when the issue carries a (legacy) Lighter-Side item with a real link."""
    ls = issue.lighter_side
    return isinstance(ls, dict) and bool((ls.get("url") or "").strip())


def _lighter_side_item(ls: dict) -> Item:
    """A *detached* Item carrying the Lighter-Side dict, so the standard item
    renderers (headline link, ' — Source' suffix, blurb, scheme allowlist) apply
    unchanged. ``source`` is set to None explicitly so reading ``.source`` during
    render never triggers an async lazy-load (which would raise MissingGreenlet).
    """
    return Item(
        title=ls.get("title") or "A lighter note",
        url=ls.get("url") or "",
        blurb=ls.get("blurb") or None,
        source_label=ls.get("source_name") or None,
        source=None,
        author=ls.get("author") or None,
        author_affiliation=ls.get("affiliation") or None,
        recommended=False,  # the light note is never "recommended reading"
    )


def _issue_quick_takes(issue: Issue) -> list[dict]:
    """The issue's valid Quick-Take snapshots (dicts with a real URL), or []."""
    takes = issue.quick_takes
    if not isinstance(takes, list):
        return []
    return [
        qt for qt in takes
        if isinstance(qt, dict) and bool((qt.get("url") or "").strip())
    ]


def _snapshot_name(entry: dict) -> dict | None:
    """A snapshot's ``author_name`` (the X display name its post was credited
    with at assembly) as the stamp ``x_author_name`` reads on a detached Item."""
    name = entry.get("author_name")
    return {X_NAME_KEY: name} if name else None


def author_name_snapshot(item: Item | None, prev: dict | None = None) -> dict:
    """The ``author_name`` key a card or ICYMI snapshot stores: the X display
    name its post is credited with today (``x_author_name``), else the one
    the entry it replaces carried. ``{}`` when there is none, so a snapshot
    of anything but a named X post keeps its shape."""
    name = (x_author_name(item) if item is not None else "") or (prev or {}).get("author_name")
    return {"author_name": name} if name else {}


def _quick_take_item(qt: dict) -> Item:
    """A *detached* Item carrying one Quick-Take dict, so ``_fmt_source`` builds
    the same "Author, Affiliation via Site" attribution as every other surface.
    ``source=None`` explicitly — see ``_lighter_side_item``."""
    return Item(
        title=qt.get("title") or "",
        url=qt.get("url") or "",
        source_label=qt.get("source_name") or None,
        source=None,
        author=qt.get("author") or None,
        author_affiliation=qt.get("affiliation") or None,
        engagement=_snapshot_name(qt),
        recommended=False,
    )


def _quick_take_attribution(qt: dict) -> str:
    """The card's "— @handle via X" line (or "" when nothing is known)."""
    src = _fmt_source(_quick_take_item(qt))
    return f"— {src}" if src else ""


# --- In Case You Missed It ----------------------------------------------------
#
# Stored on Issue.icymi (see pipeline/assemble._attach_icymi): the rare OLDER
# piece whose salience has risen since it was published and which no edition
# has covered — a display-only snapshot list ``[{"title", "url", "blurb",
# "blurb_spans", "source_name", "author", "affiliation", "published"}]``.
# Rendered after the Quick Takes and before the check-ins, on every surface,
# through the NEWS-ITEM renderers (headline / attribution / blurb with inline
# links) via a detached Item, under a "First published …" kicker that sits
# ABOVE the headline on every surface — the standard position, so a reader
# sees the piece's age before its title (an older piece is the section's whole
# point). Hidden when the list is empty — the usual day.

# Sentence case like the other email headings ("Top story", "Other news",
# "Quick takes"); the text part upper-cases it, the web page uses the same.
ICYMI_HEADING = "In case you missed it"


def _issue_icymi(issue: Issue) -> list[dict]:
    """The issue's valid ICYMI snapshots (dicts with a real URL), or []."""
    entries = getattr(issue, "icymi", None)
    if not isinstance(entries, list):
        return []
    return [
        e for e in entries
        if isinstance(e, dict) and bool((e.get("url") or "").strip())
    ]


def _icymi_item(e: dict) -> Item:
    """A *detached* Item carrying one ICYMI entry, so the news-item renderers
    (``_item_block`` / ``_item_html`` / ``blurb_html`` / ``blurb_markdown``)
    draw the entry exactly like a story — same attribution line, same
    inline-link contract. ``source=None`` explicitly — see ``_lighter_side_item``."""
    return Item(
        title=e.get("title") or "",
        url=e.get("url") or "",
        blurb=e.get("blurb") or None,
        blurb_spans=e.get("blurb_spans") or None,
        source_label=e.get("source_name") or None,
        source=None,
        author=e.get("author") or None,
        author_affiliation=e.get("affiliation") or None,
        engagement=_snapshot_name(e),
        recommended=False,
    )


def _icymi_published(e: dict) -> str:
    """The entry's "First published <when>" tag, or "" when the date is unknown."""
    when = (e.get("published") or "").strip()
    return f"First published {when}" if when else ""


# --- Notable AI Releases --------------------------------------------------------
#
# Stored on Issue.releases (see pipeline/assemble._attach_releases): the
# window's model/product releases as a standardised one-line register —
# ``[{"name", "url", "thread_url", "aa_score", "cost", "kind", "note",
# "source_name"}]``. Rendered right under the news on every surface (Funding
# and Fellowships follows it) as one line per release: the name linked to its
# announcement, then the launch thread, the Artificial Analysis score and the
# cached/in/out cost where the editor could read them, then the one-clause
# note. Hidden when the list is empty. The stories and cards carry the detail
# — this is the register.

RELEASES_HEADING = "Notable AI releases"
# The separator between a release line's fields, on every surface.
RELEASE_SEP = " · "


def _issue_releases(issue: Issue) -> list[dict]:
    """The issue's valid release snapshots (dicts with a real URL), or []."""
    entries = getattr(issue, "releases", None)
    if not isinstance(entries, list):
        return []
    return [
        e for e in entries
        if isinstance(e, dict) and bool((e.get("url") or "").strip())
    ]


# The editor writes cost as "$<cached> / $<in> / $<out> per MTok" (the
# releases prompt), with "—" for a price it couldn't find — which a reader
# saw as "— / $2 / $10 per MTok" and couldn't decode (2026-10-07 connector
# test). Rendered labelled, the unknown slot dropped.
_COST_SLOTS_RE = re.compile(r"^\s*(\S+)\s*/\s*(\S+)\s*/\s*(\S+)\s+per\s+MTok\s*$", re.IGNORECASE)
_COST_UNKNOWN = {"—", "–", "-", "n/a", "na", "?", "unknown", ""}


def release_cost_text(cost: str) -> str:
    """``"$0.30 / $3 / $15 per MTok"`` → ``"$0.30 cached / $3 in / $15 out per
    MTok"``; an unknown slot is left out (``"$2 in / $10 out per MTok"``).
    Anything not in the three-slot form passes through unchanged."""
    m = _COST_SLOTS_RE.match(cost or "")
    if not m:
        return cost
    parts = [f"{v} {label}" for v, label in zip(m.groups(), ("cached", "in", "out"))
             if v.lower() not in _COST_UNKNOWN]
    return " / ".join(parts) + " per MTok" if parts else ""


def _release_figures(e: dict) -> list[str]:
    """The line's standardised figure fields, in order, blanks omitted:
    kind, Artificial Analysis score, cost (labelled — ``release_cost_text``)."""
    out: list[str] = []
    for k in ("kind", "aa_score", "cost"):
        v = str(e.get(k) or "").strip()
        if k == "cost":
            v = release_cost_text(v)
        # "open weights · open weights": the kind tag and a free-weights cost
        # say the same thing — print it once.
        if v and v.lower() not in {f.lower() for f in out}:
            out.append(v)
    return out


def _release_line_text(e: dict) -> list[str]:
    """One release as plain-text lines: the standardised fields on the first
    line (name · kind · score · cost — note), then the announcement URL and
    the launch thread each on its own line (clients auto-linkify)."""
    name = (e.get("name") or "").strip() or e["url"]
    head = RELEASE_SEP.join([name, *_release_figures(e)])
    note = (e.get("note") or "").strip()
    lines = [f"- {head}" + (f" — {note}" if note else "")]
    lines.append(f"  {e['url']}")
    thread = (e.get("thread_url") or "").strip()
    if thread:
        lines.append(f"  Thread: {thread}")
    return lines


def _release_line_html(e: dict) -> str:
    """One release as inline-styled HTML: linked name · [thread] · figures —
    note. Every span escaped; both hrefs gated by the http(s) allowlist."""
    name = escape((e.get("name") or "").strip() or e["url"])
    href = _href(e.get("url"))
    parts = [
        f'<a href="{escape(href, quote=True)}" style="{_LINK_STYLE};font-weight:600">'
        f"{name}</a>" if href else f"<strong>{name}</strong>"
    ]
    thread = _href(e.get("thread_url"))
    if thread:
        parts.append(
            f'<a href="{escape(thread, quote=True)}" style="{_LINK_STYLE}">thread</a>'
        )
    parts += [
        f'<span style="{_MUTED};font-size:13px">{escape(f)}</span>'
        for f in _release_figures(e)
    ]
    line = escape(RELEASE_SEP).join(parts)
    note = (e.get("note") or "").strip()
    if note:
        line += f' <span style="{_MUTED}">— {escape(note)}</span>'
    return line


# --- Funding and Fellowships -----------------------------------------------------
#
# Stored on Issue.funding (see ai_news/funding.py and docs/funding.md): the
# opportunities this edition lists, snapshotted from the funding table at
# assembly — ``[{"opportunity_id", "why", "name", "funder", "kind", "note",
# "url", "deadline", "rolling", "size", "length", "place", ...}]``, ``why``
# being "new" (first listing) or "closing" (the one reminder before it closes) and ``deadline`` an ISO date
# or "". Rendered right under Notable AI Releases and before the Quick Takes
# on every surface (the maintainer's order, 2026-12-11); hidden when the list
# is empty. A date here was found by our own code, written out (day, month,
# year) in the HTML our fetch received from the linked page, in the sentence
# stored beside it (``deadline_quote``) — the renderers only format it.

FUNDING_HEADING = "Funding and Fellowships"
# The sub-label over the reminder lines, on every surface.
FUNDING_CLOSING_LABEL = "Closing soon"
FUNDING_ROLLING = "Rolling"
# What the reviewer's check block, the editor's prompt and the tooling print
# for a line whose page gave no date our code could check. A reader's line
# prints nothing in its place (``funding_tail``): its name already links the
# page, so "See page for dates", which every surface printed until
# 2026-12-11, told a reader nothing (the maintainer's ask that morning).
FUNDING_NO_DATE = "No date given"


# The snapshot's text fields. A field that is not a string reads as "", and
# the ones printed inside a line are read as one line.
_FUNDING_TEXT_FIELDS = ("opportunity_id", "why", "funder", "kind", "note", "deadline",
                        "deadline_quote", "size", "length", "place")
_FUNDING_ONE_LINE_FIELDS = ("name", "funder", "kind", "note", "size", "length", "place")


def funding_entries(entries) -> list[dict]:
    """The ONE reader of a stored funding snapshot list: every surface (the
    email, the web, search, MCP, the preview, the revise and correction
    prompts) takes its lines from here, never from ``Issue.funding`` itself.

    A strict shape, not a repair: an entry is kept only when it is a dict
    whose ``name`` is a non-empty string and whose ``url`` is a non-empty
    string with no whitespace in it (a URL is printed raw on its own line in
    the plain-text email, so a newline in one would forge a line). Every other
    text field that is not a string becomes "", ``rolling`` is true only for a
    real ``True`` (a stored "false" is not rolling), ``fact_quotes`` keeps only
    its lists of strings, and the one-line fields (``name``, ``funder``,
    ``kind``, ``note`` and the three facts) have their whitespace collapsed to
    single spaces, so no line can carry a line break into the plain-text email
    or the MCP text.
    Returns new dicts; the stored list is never mutated."""
    if not isinstance(entries, list):
        return []
    out: list[dict] = []
    for e in entries:
        if not isinstance(e, dict):
            continue
        name, url = e.get("name"), e.get("url")
        if not (isinstance(name, str) and isinstance(url, str)):
            continue
        url = url.strip()
        if not url or any(c.isspace() or not c.isprintable() for c in url):
            continue
        line = dict(e, name=name, url=url, rolling=e.get("rolling") is True)
        for key in _FUNDING_TEXT_FIELDS:
            if not isinstance(line.get(key), str):
                line[key] = ""
        for key in _FUNDING_ONE_LINE_FIELDS:
            line[key] = " ".join(line[key].split())
        quotes = line.get("fact_quotes")
        line["fact_quotes"] = {
            k: [q for q in v if isinstance(q, str)]
            for k, v in (quotes.items() if isinstance(quotes, dict) else ()) if isinstance(v, list)}
        if line["name"]:
            out.append(line)
    return out


def funding_facts(e: dict) -> list[str]:
    """A gated line's size, length and place, in that order, blanks left
    out. An edition from before migration 0044 has none: its note carries them."""
    return [v for v in (e.get("size"), e.get("length"), e.get("place")) if v]


def _issue_funding(issue) -> list[dict]:
    """``Issue.funding`` through the one gate, ``funding_entries``; [] when
    the edition lists none."""
    return funding_entries(getattr(issue, "funding", None))


def funding_deadline(value) -> date | None:
    """A snapshot's ``deadline`` (an ISO string or "") or a table row's (a
    ``date`` or None) as a date; anything unreadable is no date."""
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value or "").strip())
    except ValueError:
        return None


def funding_when(deadline, rolling: bool = False, *, weekday: bool = False) -> str:
    """The one phrase that says when an opportunity closes: "Closes 27 Jan
    2027" (``weekday`` gives "Closes Wed 27 Jan", for a reminder a few days
    out), "Rolling", or "No date given" when the page gave us no date we
    could check. That last one is for the reviewer, the editor and the
    tooling only: a reader's line leaves the phrase out (``funding_tail``)."""
    d = funding_deadline(deadline)
    if d:
        return f"Closes {d:%a} {d.day} {d:%b}" if weekday else f"Closes {d.day} {d:%b %Y}"
    return FUNDING_ROLLING if rolling else FUNDING_NO_DATE


def split_funding(entries: list[dict]) -> tuple[list[dict], list[dict]]:
    """An edition's funding lines as (first listings, closing reminders), each
    in stored order. Anything not marked "closing" is a first listing."""
    closing = [e for e in entries if e.get("why") == "closing"]
    return [e for e in entries if e.get("why") != "closing"], closing


def funding_numbered(entries: list[dict]) -> list[tuple[int, dict]]:
    """Gated funding lines (``funding_entries``) numbered as the email lists
    them (first listings, then reminders), from 1: the numbers the preview's
    check block, the editor's prompt and the removal notes all use, so
    "line 2" is one line to the reviewer, the editor and the ack."""
    new, closing = split_funding(entries)
    return list(enumerate([*new, *closing], 1))


def funding_tail(e: dict, *, closing: bool = False) -> tuple[str, str]:
    """What follows the dash on an opportunity's line, as (note, when): the
    one-clause note, then the size, length and place our code read from the
    page, each ending in a full stop ("" on a reminder, which is the
    short form, and when the row has neither) and the closing phrase
    (``funding_when``, with the weekday on a reminder; "" when the page gave
    no date and the row is not rolling, so an undated line ends at its note).
    Every surface builds its line from these two, so they cannot word a date
    differently, and each leaves out the dash when both are empty."""
    note = "" if closing else (e.get("note") or "").strip().rstrip(".").strip()
    rolling = bool(e.get("rolling"))
    dated = funding_deadline(e.get("deadline")) is not None
    when = funding_when(e.get("deadline"), rolling, weekday=closing) if dated or rolling else ""
    facts = "" if closing else RELEASE_SEP.join(funding_facts(e))
    # "Washington, D.C." brings its own full stop.
    note = " ".join(part if part.endswith(".") else f"{part}." for part in (note, facts) if part)
    return note, (f"{when}." if when else "")


def _funding_who(e: dict) -> list[str]:
    """A line's funder and kind tag, blanks omitted."""
    return [v for v in ((e.get("funder") or "").strip(), (e.get("kind") or "").strip()) if v]


def _funding_line_text(e: dict, *, closing: bool = False) -> list[str]:
    """One opportunity as plain-text lines: name · funder · kind — note, the
    closing phrase, then the page's URL on its own line. A reminder is the
    short form: no note, and the weekday in the date. An undated line has no
    closing phrase, and no dash either when it has no note."""
    head = RELEASE_SEP.join([e["name"].strip(), *_funding_who(e)])
    tail = " ".join(part for part in funding_tail(e, closing=closing) if part)
    return [f"- {head} — {tail}" if tail else f"- {head}", f"  {e['url']}"]


def _funding_line_html(e: dict, *, closing: bool = False) -> str:
    """One opportunity as inline-styled HTML, the fields of
    ``_funding_line_text``. Every span escaped; the href gated by the http(s)
    allowlist."""
    name = escape(e["name"].strip())
    href = _href(e.get("url"))
    parts = [
        f'<a href="{escape(href, quote=True)}" style="{_LINK_STYLE};font-weight:600">'
        f"{name}</a>" if href else f"<strong>{name}</strong>"
    ]
    parts += [f'<span style="{_MUTED};font-size:13px">{escape(w)}</span>' for w in _funding_who(e)]
    line = escape(RELEASE_SEP).join(parts)
    note, when = funding_tail(e, closing=closing)
    if note:
        line += f' <span style="{_MUTED}">— {escape(note)}</span>'
    elif when:
        line += " —"
    if when:
        line += f' <span style="white-space:nowrap">{escape(when)}</span>'
    return line


# The footer's first link on a subscriber send: this edition's own archive
# page. Forwarding the mail was the only way to share an edition, and a
# forward carries the sender's personal unsubscribe link (2026-11-11).
# --- Corrections made after the send -------------------------------------------
#
# An edition corrected after it went out says so wherever it is read
# (``pipeline/corrections.py`` writes ``Issue.corrections``). The line is part
# of the edition, not page chrome: it is specific to this edition and a
# reader must never meet the corrected words without it, so both renderers
# (``render_issue_text`` here, ``templates.render_issue_body`` on the web)
# draw it themselves and no surface has to remember to.


def issue_corrections(issue) -> list[dict]:
    """The corrections a reader is shown, oldest first: the entries of
    ``Issue.corrections`` that carry a note. Everything else in an entry (the
    maintainer's request, the before/after of each change) is the audit trail
    and stays off every public surface."""
    raw = getattr(issue, "corrections", None)
    if not isinstance(raw, list):
        return []
    return [c for c in raw if isinstance(c, dict) and str(c.get("note") or "").strip()]


def correction_label(c: dict) -> str:
    """``Correction, 12 November 2026:`` — dated on the editorial calendar
    the day it was applied (``Correction:`` if the stored date is unreadable)."""
    try:
        d = date.fromisoformat(str(c.get("date") or ""))
    except ValueError:
        return "Correction:"
    return f"Correction, {d.day} {d:%B %Y}:"


def correction_line(c: dict) -> str:
    """One correction as plain text: the label, then the note."""
    return f"{correction_label(c)} {' '.join(str(c.get('note') or '').split())}"


# The edition's own page, on a small line above the footer (the maintainer,
# 2026-11-23; once only since 2026-11-24, when the footer's copy went). For a
# subscriber it is their comments link (ai_news/comments.py: the page opens
# with their form), else the plain permalink. "\u2192" renders in every mail client we send to.
READ_ON_WEB_LABEL = "Read on the web \u2192"


def _edition_permalink(issue: Issue) -> str | None:
    """``/archive/<id>`` for this edition, or None when it has no id yet.

    Callers add it only where ``unsub_url`` is set (a subscriber send, or a
    maintainer test send / the panel preview OF one): the review preview's
    edition is not public, so its link would 404. The page exists once the
    edition is SENT and that commit lands — which every caller of
    ``send_issue`` does after the send loop returns; until then the page
    says the edition is still being sent (``archive_routes._being_sent``)."""
    return f"{config.APP_BASE_URL}/archive/{issue.id}" if issue.id else None


def render_issue_text(
    issue: Issue, items: list[Item], unsub_url: str | None = None, *, banner: str = "",
    email_footer: bool = True, discuss_url: str | None = None,
) -> str:
    """Render the digest as a plain-text email.

    The lead item (position 0, the day's headline) is set apart under a
    "TOP STORY" heading; the remainder follow as a numbered "OTHER NEWS" list.
    No HTML, no styling — email clients display this verbatim and auto-linkify
    the bare URLs. ``email_footer=False`` ends at the AI caveat, without the
    reply / forward / archive lines that only make sense in a mailbox (the
    MCP tools hand the text to an AI assistant).
    """
    lines: list[str] = []
    if banner:
        lines += [banner, ""]
    lines += [issue.subject or "AI News digest", ""]
    if issue.intro:
        lines += [issue.intro, ""]
    if not items:
        lines += ["No sufficiently relevant items today.", ""]
    else:
        headline, rest = items[0], items[1:]
        lines += ["TOP STORY", ""]
        lines += _item_block(headline, lead="", indent="  ")
        if rest:
            lines += ["OTHER NEWS", ""]
            for i, item in enumerate(rest, 1):
                lines += _item_block(item, lead=f"{i}. ", indent="   ")
    # Notable AI Releases (when present): the one-line register, right under
    # the news.
    releases = _issue_releases(issue)
    if releases:
        lines += [RELEASES_HEADING.upper(), ""]
        for e in releases:
            lines += _release_line_text(e)
        lines.append("")
    # Funding and Fellowships (when present), right under the releases and
    # before the quote cards (the maintainer's order, 2026-12-11): first
    # listings, then the closing reminders under their own label.
    funding_new, funding_closing = split_funding(_issue_funding(issue))
    if funding_new or funding_closing:
        lines += [FUNDING_HEADING.upper(), ""]
        for e in funding_new:
            lines += _funding_line_text(e)
        if funding_closing:
            lines += ([""] if funding_new else []) + [f"{FUNDING_CLOSING_LABEL}:"]
            for e in funding_closing:
                lines += _funding_line_text(e, closing=True)
        lines.append("")
    # Quick Takes (when present): shortform quote cards, after the funding lines.
    # The URL keeps its own line so mail clients auto-linkify it, with the
    # attribution line directly above.
    quick_takes = _issue_quick_takes(issue)
    if quick_takes:
        lines += ["QUICK TAKES", ""]
        for i, qt in enumerate(quick_takes, 1):
            # Numbered like OTHER NEWS: a multi-paragraph post carries blank
            # lines of its own, so the blank line between takes stopped
            # marking a boundary (2026-09-22) — the running number does.
            # Every line of a multi-line quote sits under the opening quote
            # mark — the text part is displayed verbatim, so the author's
            # breaks are its own line breaks.
            quote = (qt.get("quote") or qt.get("title") or "").strip()
            lines.append(f'{i}. "' + "\n".join(
                f"   {ln}" if ln else "" for ln in quote.split("\n")
            ).lstrip() + '"')
            image_text = card_image_text(qt)
            if image_text:
                lines.append(f"   {IMAGE_TEXT_LABEL}")
                lines.append('   "' + "\n".join(
                    f"   {ln}" if ln else "" for ln in image_text.split("\n")
                ).lstrip() + '"')
            attribution = _quick_take_attribution(qt)
            if attribution:
                lines.append(f"   {attribution}")
            lines.append(f"   {qt['url']}")
            if qt.get("blurb"):
                lines.append(f"   {qt['blurb']}")
            lines.append("")
    # In Case You Missed It (rare): the older-piece entries, drawn like news
    # items (headline, URL on its own line, why-now note) under the
    # first-published kicker, between the quick takes and the check-ins.
    icymi = _issue_icymi(issue)
    if icymi:
        lines += [ICYMI_HEADING.upper(), ""]
        for e in icymi:
            when = _icymi_published(e)
            if when:
                lines.append(when)  # kicker: flush-left, right over the headline
            lines += _item_block(_icymi_item(e), lead="", indent="  ")
    # Check-ins (when present): the retrospective "N Days On" sections, after
    # ICYMI — one numbered entry per story of the old edition (title,
    # its original URL on its own line, then the what-happened-since note and
    # any follow-up links), or the pre-2026-07-29 legacy prose blob. URLs keep the text part's
    # URL-on-its-own-line / "label: URL" conventions (clients auto-linkify).
    for c in _issue_checkins(issue):
        lines += [_checkin_heading(c).upper(), ""]
        archive_url = _checkin_archive_url(c)
        significant, quiet = _split_checkin_items(c)
        if significant or quiet:
            if archive_url:
                lines += [f"Our {_checkin_edition_date(c)} edition: {archive_url}", ""]
            # The "Significant updates" sub-heading earns its line only when a
            # quiet list follows — alone it would label the section's only
            # content. "No significant updates" always carries its heading:
            # it's what excuses the missing prose.
            if significant and quiet:
                lines += [f"{CHECKIN_SIGNIFICANT_HEADING}:", ""]
            for i, ci in enumerate(significant, 1):
                lines.append(f"{i}. {_checkin_story_title(ci)}")
                orig = _href(ci.get("url"))
                if orig:
                    lines.append(f"   {orig}")
                lines.append(f"   What happened since: {ci['update'].strip()}")
                for lk in _checkin_links(ci):
                    lines.append(f"     {lk.get('title') or lk['url']}: {lk['url']}")
                lines.append("")
            if quiet:
                lines += [f"{CHECKIN_QUIET_HEADING}:", ""]
                # Numbering continues from the significant list — the two
                # sub-lists are one story list, just split by weight.
                for i, ci in enumerate(quiet, len(significant) + 1):
                    title = _checkin_story_title(ci)
                    orig = _href(ci.get("url"))
                    lines.append(f"{i}. {title}: {orig}" if orig else f"{i}. {title}")
                lines.append("")
        else:
            lines += [c["text"].strip(), ""]
            if archive_url:
                lines.append(f"  Our {_checkin_edition_date(c)} edition: {archive_url}")
            for lk in _checkin_links(c):
                lines.append(f"  {lk.get('title') or lk['url']}: {lk['url']}")
            lines.append("")
    # The two closing sections (when present): Claude's column, then the
    # lighter note. The Lighter Side reuses _item_block, so it carries the same
    # headline / URL-on-its-own-line shape as a story.
    vibes_paras = vibes_text_paragraphs(issue)
    if vibes_paras:
        lines += ["CLAUDE'S VIBES", ""]
        for para in vibes_paras:
            lines += [para, ""]
    if _has_lighter_side(issue):
        lines += ["LIGHTER SIDE", ""]
        lines += _item_block(_lighter_side_item(issue.lighter_side), lead="", indent="  ")
    # Corrections made after the send close the edition, above the caveat
    # (never in the email that went out: a sent edition has none yet).
    for c in issue_corrections(issue):
        lines += [correction_line(c), ""]
    web_url = (discuss_url or _edition_permalink(issue)) if unsub_url else None
    if web_url and email_footer:
        lines += [f"{READ_ON_WEB_LABEL} {web_url}", ""]
    lines += ["—" * 3, AI_CAVEAT]
    if not email_footer:
        return "\n".join(lines)
    lines.append(f"{OPEN_SOURCE_LEAD} {OPEN_SOURCE_LINK_TEXT}: {OPEN_SOURCE_URL}")
    lines.append(REPLY_WELCOME)
    podcast = _podcast_url()
    if podcast:
        lines.append(f"{PODCAST_LINE_LEAD} here: {podcast}")
    # Every send is forwardable — give a forwarded reader a one-line path to
    # their own subscription (the signup form lives at the site root).
    lines.append(f"Forwarded this email? Subscribe at {_signup_host()}")
    # The email shouldn't be a dead end: the archive index is where past
    # editions live (and its search). The label names only what the page
    # shows: the trends cards are hidden there for now (templates.py), and
    # until 2026-11-11 this line still promised them. The edition's own page
    # is linked once, above the footer (the maintainer's call,
    # 2026-11-24: one "read online" link only).
    lines.append(f"Past editions: {config.APP_BASE_URL}/archive")
    if unsub_url:  # omitted in previews (the maintainer isn't a subscriber)
        lines.append(f"Unsubscribe: {unsub_url}")
    return "\n".join(lines)


# --- HTML part ----------------------------------------------------------------
#
# Exists so a headline can be a real hyperlink — the visible text never shows a
# bare URL. Styling is inline (email clients strip <style> blocks) and minimal.
# Every third-party span (title, blurb, source name, URL) is escaped, and only
# http(s) URLs become hrefs — a stored URL is attacker-controlled bytes, so a
# javascript:/data: scheme must not ride into an anchor.

_BODY_STYLE = (
    "margin:0 auto;max-width:600px;padding:24px 20px;"
    "font-family:-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;"
    "font-size:15px;line-height:1.55;color:#1f2328"
)
_MUTED = "color:#6a737d"
_LINK_STYLE = "color:#0b57a4"


def _href(url: str | None) -> str | None:
    u = (url or "").strip()
    return u if u.lower().startswith(("http://", "https://")) else None


def _item_html(item: Item) -> str:
    """``<a>Headline</a> — Source`` over the blurb; unlinked if the URL is unsafe.

    A **recommended** item's headline is bold (``font-weight:600``) — the HTML
    counterpart of the plain-text ``[Recommended]`` label. This is the ONLY thing
    that bolds a headline now: it is the reader-facing "read the full piece
    rather than our summary" signal, independent of position (the top story is
    bold only when it is also recommended; it's otherwise set apart by the
    "Top story" heading alone).
    """
    title = escape(item.title or "(untitled)")
    weight = "font-weight:600;" if getattr(item, "recommended", False) else ""
    href = _href(item.url)
    if href:
        head = f'<a href="{escape(href, quote=True)}" style="{weight}{_LINK_STYLE}">{title}</a>'
    else:
        head = f'<span style="{weight}">{title}</span>'
    src = _fmt_source(item)
    if src:
        head += f' <span style="{_MUTED}">— {escape(src)}</span>'
    if item.blurb:
        head += f"<br>{blurb_html(item, link_style=_LINK_STYLE)}"
    return head


# The email card's inline styles (email clients strip <style> blocks). A boxed
# card per take — border on every side, a tint, rounded corners — so each take
# is visibly its own unit; until 2026-09-22 the only marker was a left rule,
# and two multi-paragraph takes in a row read as one wall of text.
_QT_CARD_STYLE = ("border:1px solid #d8dee4;border-radius:8px;background:#f6f8fa;"
                  "margin:0 0 12px;padding:12px 14px")
_QT_P_STYLE = ' style="margin:0 0 8px"'
_QT_P_LAST_STYLE = ' style="margin:0"'
_QT_NESTED_RULE = "border-left:2px solid #c9d1d9;padding-left:10px;color:#57606a"
_QT_NESTED_STYLE = f' style="margin:4px 0 8px;{_QT_NESTED_RULE}"'
# The closing block carries no bottom margin (the card's own padding is the
# gap), nested or not — the archive's ``p:last-child`` rule, inlined.
_QT_NESTED_LAST_STYLE = f' style="margin:4px 0 0;{_QT_NESTED_RULE}"'


def _quick_take_html(qt: dict) -> str:
    """One Quick-Take quote card: a boxed blockquote quoting the item's own
    text (``quote_html`` — tight paragraphs, nested lines for the author's
    own quoting), with a muted attribution line linking to the original post.

    Same safety rules as every surface: all third-party spans escaped, the
    href gated by the http(s) allowlist (an unsafe URL renders as plain text).
    Inline styles only — email clients strip <style> blocks, and a Twitter
    embed (script + iframe) is impossible in email, hence the styled card.
    """
    quote = quote_html((qt.get("quote") or qt.get("title") or "").strip(),
                       p_attr=_QT_P_STYLE, p_last_attr=_QT_P_LAST_STYLE,
                       nested_attr=_QT_NESTED_STYLE,
                       nested_last_attr=_QT_NESTED_LAST_STYLE)
    image_text = card_image_text(qt)
    if image_text:
        # The picture's words, set off like a passage the author quotes.
        quote += (f'<p style="font-size:13px;{_MUTED};margin:10px 0 4px">'
                  f'{escape(IMAGE_TEXT_LABEL)}</p>'
                  + quote_html(image_text, p_attr=_QT_NESTED_STYLE,
                               p_last_attr=_QT_NESTED_LAST_STYLE,
                               nested_attr=_QT_NESTED_STYLE,
                               nested_last_attr=_QT_NESTED_LAST_STYLE))
    parts = [f'<blockquote style="{_QT_CARD_STYLE}">{quote}']
    attribution = escape(_quick_take_attribution(qt))
    href = _href(qt.get("url"))
    if href:
        link = (f'<a href="{escape(href, quote=True)}" style="{_LINK_STYLE}">'
                "View post</a>")
        attribution = f"{attribution} &middot; {link}" if attribution else link
    if attribution:
        parts.append(
            f'<p style="font-size:13px;{_MUTED};margin:8px 0 0">{attribution}</p>'
        )
    if qt.get("blurb"):
        parts.append(
            f'<p style="font-size:13px;{_MUTED};margin:6px 0 0">'
            f'{escape(qt["blurb"])}</p>'
        )
    parts.append("</blockquote>")
    return "".join(parts)


def _icymi_html(e: dict) -> str:
    """One ICYMI entry: a muted "First published …" kicker over the news-item
    markup (linked headline, attribution, blurb with inline links). Same
    safety rules as every surface — ``_item_html`` escapes every span and
    gates the href by the http(s) allowlist."""
    parts = []
    when = _icymi_published(e)
    if when:
        parts.append(f'<span style="font-size:13px;{_MUTED}">{escape(when)}</span><br>')
    parts.append(_item_html(_icymi_item(e)))
    return "".join(parts)


def _section_html(label: str) -> str:
    return _section_html_raw(escape(label))


def _section_html_raw(inner: str) -> str:
    """Section heading over pre-built (already-escaped) inner HTML — the
    check-in heading embeds a link over its label ("Check in — <a>30 Days
    On</a>"); everything else goes through :func:`_section_html`."""
    return (
        f'<h2 style="font-size:12px;letter-spacing:1px;text-transform:uppercase;'
        f'{_MUTED};margin:24px 0 10px">{inner}</h2>'
    )


def _checkin_sub_html(label: str) -> str:
    """A check-in sub-heading ("Significant updates" / "No significant
    updates") — smaller than a section heading; it divides one section."""
    return (
        f'<p style="font-size:13px;font-weight:600;margin:8px 0 4px">'
        f"{escape(label)}</p>"
    )


def _checkin_quiet_link_html(ci: dict) -> str:
    """One quiet check-in story as a bare linked headline (no note, no
    follow-up links — the sub-heading above it already says why)."""
    title = escape(_checkin_story_title(ci))
    orig = _href(ci.get("url"))
    if not orig:
        return title
    return f'<a href="{escape(orig, quote=True)}" style="{_LINK_STYLE}">{title}</a>'


# --- the inbox preview line ("preheader") ---------------------------------------
#
# A mail client builds the preview beside the subject from the HTML part's
# first visible text. That was the subject again (the <h1>) and then the lead
# headline the subject already paraphrases, so stories 2+ and every section
# under them never reached the inbox line (2026-11-11). The email now opens
# with a hidden line naming what ELSE is in the edition, built from the stored
# edition alone (no model call), followed by zero-width padding so a client
# with room left doesn't pull the <h1> in after it.
#
# It names things, never counts them. Until 2026-12-14 it ended in section
# counts ("1 release · 6 quick takes · 30 Days On"), and once editions settled
# at one or two stories, both named by the subject, most mornings it was those
# counts alone. The maintainer, that morning: "This 'also' line should be other
# stories headings or quick takes, if possible, not a list of the number of
# items (which the reader doesn't really care about)". So it now holds, best
# first: the stories the subject doesn't name, who wrote the quick takes, the
# releases' names, then on a thin day the ICYMI headline, the funding lines'
# names and the check-ins' labels.
#
# A phone shows 90 to 140 characters of it; the client cuts the rest itself, so
# the best goes first, and the line we build stops at the last whole entry that
# fits in PREHEADER_MAX_CHARS, never inside a headline or a name.
PREHEADER_MAX_CHARS = 140
# Who wrote the quick takes: at most this many names, in card order.
PREHEADER_QUICK_TAKE_NAMES = 3
_PREHEADER_SEP = " · "
# The subject names the edition's top two stories on every path that writes
# one: the editor's "Digest: <top story>, <second story>" at assembly, revise
# and correction (llm/prompts.py), and provider.grounded_subject wherever that
# pair changed under the editor's line (a lead-slot story lost at assembly or
# revise, or a revise that moved the top two and kept the old subject). So
# the preview starts at the third story. Until 2026-11-24 it started at the
# second, and every edition of two or more stories from 2026-11-12 repeated
# the subject's second story in the inbox ("Digest: Microsoft's perplexity
# score, Huang reinstated at Nvidia" over "Also: Jensen Huang Reinstated as
# Nvidia CEO · …").
SUBJECT_STORIES = 2
_PREHEADER_STYLE = (
    "display:none;max-height:0;max-width:0;overflow:hidden;opacity:0;"
    "mso-hide:all;font-size:1px;line-height:1px;color:#ffffff"
)
_PREHEADER_PAD = "&#847;&zwnj;&nbsp;" * 100


def _page(url: str | None) -> str:
    """A URL compared as a page: host without ``www.``, path without its
    trailing slash, query kept. Enough to tell a release line from the story
    that announced it, which link the same page."""
    p = urlparse((url or "").strip())
    host = p.netloc.lower().removeprefix("www.")
    return f"{host}{p.path.rstrip('/')}" + (f"?{p.query}" if p.query else "")


def _quick_take_name(qt: dict) -> str:
    """Who a card quotes, as its attribution line names them: the X display
    name we hold, else the byline (an ``@handle``, or "First et al."); ""
    when the card names nobody."""
    item = _quick_take_item(qt)
    return x_author_name(item) or (_short_author(item.author) if item.author else "")


def _quick_takes_forms(names: list[str], cards: int, unnamed: bool) -> list[str]:
    """The quick takes as one preview entry, longest form first: "Quick takes
    from A, B and C", then two names, then one. "and more" when the form
    leaves out a card's author (or a card names nobody)."""
    lead = "Quick take from " if cards == 1 else "Quick takes from "
    forms = []
    for k in range(min(len(names), PREHEADER_QUICK_TAKE_NAMES), 0, -1):
        shown = names[:k]
        if k < len(names) or unnamed:
            body = ", ".join(shown) + " and more"
        elif k == 1:
            body = shown[0]
        else:
            body = ", ".join(shown[:-1]) + " and " + shown[-1]
        forms.append(lead + body)
    return forms


def _preheader_entries(issue: Issue, items: list[Item]) -> list[list[str]]:
    """What the preview line may name, best first; each entry is its forms,
    longest first (only the quick takes have more than one). Whitespace is
    collapsed, a URL-titled row (a page we couldn't read) is skipped, and
    nothing is named twice."""
    entries: list[list[str]] = []
    seen: set[str] = set()

    def add(text: str | None) -> None:
        text = " ".join((text or "").split())
        if (text and not text.lower().startswith(("http://", "https://"))
                and text.casefold() not in seen):
            seen.add(text.casefold())
            entries.append([text])

    for it in items[SUBJECT_STORIES:]:
        add(it.title)
    card_names = [" ".join(_quick_take_name(qt).split()) for qt in _issue_quick_takes(issue)]
    names: list[str] = []
    for name in card_names:
        if name and name.casefold() not in {n.casefold() for n in names}:
            names.append(name)
    if names:
        entries.append(_quick_takes_forms(names, len(card_names), "" in card_names))
    # A release that is one of today's stories (the same page), or that the
    # subject already names, would say the same thing twice.
    story_pages = {_page(it.url) for it in items}
    subject = issue.subject or ""
    for e in _issue_releases(issue):
        name = (e.get("name") or "").strip()
        if _page(e["url"]) in story_pages or (
            name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", subject, re.IGNORECASE)
        ):
            continue
        add(name)
    for e in _issue_icymi(issue):
        add(e.get("title"))
    new, closing = split_funding(_issue_funding(issue))
    for e in [*new, *closing]:
        add(e["name"])
    for c in _issue_checkins(issue):
        add(_checkin_label(c))
    return entries


def _preheader_text(issue: Issue, items: list[Item]) -> str:
    """The preview line: "Also: " and the entries ``_preheader_entries``
    lists, joined by " · ", each taken whole in its longest form that still
    fits ``PREHEADER_MAX_CHARS`` (one that doesn't fit is passed over for the
    next). Only when no entry fits whole is the first one cut, at a word,
    with "…". "" when there is nothing to name: the client's own fallback (the
    subject, then the lead) is then all it has. The Vibes column (every
    edition has one, untitled) is left out."""
    entries = _preheader_entries(issue, items)
    if not entries:
        return ""
    lead = "Also: " if items else ""
    line = lead
    for forms in entries:
        sep = _PREHEADER_SEP if line != lead else ""
        for form in forms:
            if len(line) + len(sep) + len(form) <= PREHEADER_MAX_CHARS:
                line += sep + form
                break
    if line == lead:
        cut = (lead + entries[0][-1])[: PREHEADER_MAX_CHARS - 1].rsplit(" ", 1)[0]
        line = cut.rstrip(" ·,;:—–-") + "…"
    return line


def _preheader_html(issue: Issue, items: list[Item]) -> str:
    line = _preheader_text(issue, items)
    if not line:
        return ""
    return f'<div style="{_PREHEADER_STYLE}">{escape(line)}{_PREHEADER_PAD}</div>'


def render_issue_html(
    issue: Issue, items: list[Item], unsub_url: str | None = None, *,
    discuss_url: str | None = None,
) -> str:
    """Render the digest as a simple inline-styled HTML email.

    Mirrors :func:`render_issue_text` section for section — same headline /
    blurb / footer content — but headlines are hyperlinks and the footer links
    use anchor text instead of bare URLs.
    """
    parts: list[str] = [
        f'<h1 style="font-size:20px;margin:0 0 12px">'
        f'{escape(issue.subject or "AI News digest")}</h1>'
    ]
    if issue.intro:
        parts.append(f'<p style="margin:0">{escape(issue.intro)}</p>')
    if not items:
        parts.append('<p style="margin:16px 0 0">No sufficiently relevant items today.</p>')
    else:
        headline, rest = items[0], items[1:]
        parts.append(_section_html("Top story"))
        # The top story is set apart by its heading alone — not a larger or bolder
        # font. Bold now means "recommended" (so the lead is bold only when it is
        # also flagged recommended, via _item_html), never "this is the lead".
        parts.append(f'<p style="margin:0">{_item_html(headline)}</p>')
        if rest:
            parts.append(_section_html("Other news"))
            lis = "".join(f'<li style="margin:0 0 12px">{_item_html(it)}</li>' for it in rest)
            parts.append(f'<ol style="margin:0;padding-left:22px">{lis}</ol>')
    # Notable AI Releases: the one-line register, right under the news.
    releases = _issue_releases(issue)
    if releases:
        parts.append(_section_html(RELEASES_HEADING))
        lis = "".join(
            f'<li style="margin:0 0 6px">{_release_line_html(e)}</li>' for e in releases
        )
        parts.append(f'<ul style="margin:0;padding-left:18px">{lis}</ul>')
    # Funding and Fellowships, right under the releases (the maintainer's
    # order, 2026-12-11): first listings, then the closing reminders.
    funding_new, funding_closing = split_funding(_issue_funding(issue))
    if funding_new or funding_closing:
        parts.append(_section_html(FUNDING_HEADING))
        if funding_new:
            lis = "".join(
                f'<li style="margin:0 0 6px">{_funding_line_html(e)}</li>' for e in funding_new
            )
            parts.append(f'<ul style="margin:0;padding-left:18px">{lis}</ul>')
        if funding_closing:
            parts.append(
                f'<p style="font-size:13px;{_MUTED};margin:10px 0 4px">'
                f"{escape(FUNDING_CLOSING_LABEL)}</p>"
            )
            lis = "".join(
                f'<li style="margin:0 0 6px">{_funding_line_html(e, closing=True)}</li>'
                for e in funding_closing
            )
            parts.append(f'<ul style="margin:0;padding-left:18px">{lis}</ul>')
    # Quick Takes: shortform quote cards, after the funding lines.
    quick_takes = _issue_quick_takes(issue)
    if quick_takes:
        parts.append(_section_html("Quick takes"))
        parts.extend(_quick_take_html(qt) for qt in quick_takes)
    # In Case You Missed It (rare): older-piece entries, drawn like news items.
    icymi = _issue_icymi(issue)
    if icymi:
        parts.append(_section_html(ICYMI_HEADING))
        parts.extend(f'<p style="margin:0 0 12px">{_icymi_html(e)}</p>' for e in icymi)
    # Check-ins: the retrospective "N Days On" sections, after ICYMI.
    # New shape: the heading links the label to the old edition's archive page,
    # then a numbered list — each story's original headline hyperlinked, its
    # what-happened-since note with the follow-up links hyperlinked inline on
    # the words they belong to, and any link that couldn't go inline
    # (model-found → allowlisted) as a muted trailing line. Legacy blob entries
    # (pre 2026-07-29) keep the old prose-plus-refs rendering.
    for c in _issue_checkins(issue):
        archive_url = _checkin_archive_url(c)
        significant, quiet = _split_checkin_items(c)
        if significant or quiet:
            label = escape(_checkin_label(c))
            if archive_url:
                label = (
                    f'<a href="{escape(archive_url, quote=True)}" '
                    f'style="{_LINK_STYLE}">{label}</a>'
                )
            parts.append(_section_html_raw(f"{escape(CHECKIN_HEADING_PREFIX)}{label}"))
            # Sub-heading gating mirrors the text part: "Significant updates"
            # only when a quiet list follows; the quiet heading always (it is
            # what explains the prose-free links under it).
            if significant and quiet:
                parts.append(_checkin_sub_html(CHECKIN_SIGNIFICANT_HEADING))
            lis: list[str] = []
            for ci in significant:
                title = escape(_checkin_story_title(ci))
                orig = _href(ci.get("url"))
                head = (
                    f'<a href="{escape(orig, quote=True)}" style="{_LINK_STYLE}">'
                    f"{title}</a>" if orig else title
                )
                li = (
                    f'<p style="margin:0">{head}</p>'
                    f'<p style="margin:2px 0 0"><em>What happened since:</em> '
                    f'{checkin_update_html(ci, link_style=_LINK_STYLE)}</p>'
                )
                refs = " &middot; ".join(
                    f'<a href="{escape(_href(lk["url"]), quote=True)}" '
                    f'style="{_LINK_STYLE}">{escape(lk.get("title") or lk["url"])}</a>'
                    for lk in _checkin_trailing_links(ci)
                )
                if refs:
                    li += f'<p style="font-size:13px;{_MUTED};margin:2px 0 0">{refs}</p>'
                lis.append(f'<li style="margin:0 0 12px">{li}</li>')
            if lis:
                parts.append(f'<ol style="margin:0;padding-left:22px">{"".join(lis)}</ol>')
            if quiet:
                parts.append(_checkin_sub_html(CHECKIN_QUIET_HEADING))
                # One story per line, numbering continued from the significant
                # list — the two sub-lists are one story list. The number is
                # baked into the text, NOT an <ol start=>: Outlook's Word
                # engine drops start/value, which would silently restart the
                # quiet numbering at 1 alongside the significant list's.
                # padding-left 4px (not the <ol>'s 22px): the ol's markers
                # render right-aligned INSIDE its padding, so a 22px-padded
                # baked number would sit where the significant TEXT starts —
                # 4px puts it roughly under the markers instead.
                parts.extend(
                    f'<p style="font-size:13px;{_MUTED};margin:0 0 2px;'
                    f'padding-left:4px">{i}. {_checkin_quiet_link_html(ci)}</p>'
                    for i, ci in enumerate(quiet, len(significant) + 1)
                )
            continue
        parts.append(_section_html(_checkin_heading(c)))
        parts.append(f'<p style="margin:0">{escape(c["text"].strip())}</p>')
        refs_l: list[str] = []
        if archive_url:
            refs_l.append(
                f'<a href="{escape(archive_url, quote=True)}" style="{_LINK_STYLE}">'
                f"Our {escape(_checkin_edition_date(c))} edition</a>"
            )
        refs_l.extend(
            f'<a href="{escape(_href(lk["url"]), quote=True)}" style="{_LINK_STYLE}">'
            f'{escape(lk.get("title") or lk["url"])}</a>'
            for lk in _checkin_links(c)
        )
        if refs_l:
            parts.append(
                f'<p style="font-size:13px;{_MUTED};margin:4px 0 0">'
                + " &middot; ".join(refs_l) + "</p>"
            )
    # Closing sections: Claude's Vibes (the column), then the Lighter Side note.
    vibes_paras = vibes_html_paragraphs(issue, link_style=_LINK_STYLE)
    if vibes_paras:
        parts.append(_section_html("Claude's Vibes"))
        parts.append(
            "".join(f'<p style="margin:0 0 10px">{p}</p>' for p in vibes_paras)
        )
    if _has_lighter_side(issue):
        parts.append(_section_html("Lighter side"))
        parts.append(
            f'<p style="margin:0">{_item_html(_lighter_side_item(issue.lighter_side))}</p>'
        )
    # Only a test send or panel preview of an already-corrected edition gets
    # here with any: kept in step with the text part.
    parts.extend(
        f'<p style="font-size:14px;{_MUTED};margin:18px 0 0">'
        f"<strong>{escape(correction_label(c))}</strong> "
        f"{escape(' '.join(str(c.get('note') or '').split()))}</p>"
        for c in issue_corrections(issue)
    )
    web_url = (discuss_url or _edition_permalink(issue)) if unsub_url else None
    web_link = (
        f'<a href="{escape(web_url, quote=True)}" style="{_LINK_STYLE}">'
        f"{escape(READ_ON_WEB_LABEL)}</a>" if web_url else ""
    )
    if web_link:
        parts.append(f'<p style="margin:22px 0 0;font-size:14px">{web_link}</p>')
    links = (
        f'<a href="{escape(config.APP_BASE_URL + "/archive", quote=True)}" '
        f'style="{_LINK_STYLE}">Past editions</a>'
    )
    if unsub_url:  # no unsubscribe link without a recipient token
        links += (
            f' &middot; <a href="{escape(unsub_url, quote=True)}" '
            f'style="{_LINK_STYLE}">Unsubscribe</a>'
        )
    # Forwarded-reader CTA: a real hyperlink (host as anchor text, no bare URL).
    subscribe = (
        "Forwarded this email? "
        f'<a href="{escape(config.APP_BASE_URL, quote=True)}" '
        f'style="{_LINK_STYLE}">Subscribe at {escape(_signup_host())}</a>'
    )
    podcast = _podcast_url()
    listen = (
        f'{escape(PODCAST_LINE_LEAD)} <a href="{escape(podcast, quote=True)}" '
        f'style="{_LINK_STYLE}">here</a>.<br>'
    ) if podcast else ""
    open_source = (
        f'{escape(OPEN_SOURCE_LEAD)} <a href="{escape(OPEN_SOURCE_URL, quote=True)}" '
        f'style="{_LINK_STYLE};white-space:nowrap">{escape(OPEN_SOURCE_LINK_TEXT)}</a>.'
    )
    parts.append(
        '<hr style="border:none;border-top:1px solid #d8dee4;margin:28px 0 12px">'
        f'<p style="font-size:13px;{_MUTED};margin:0">'
        f"{escape(AI_CAVEAT)}<br>{open_source}<br>{escape(REPLY_WELCOME)}<br>{listen}"
        f"{subscribe}<br>{links}</p>"
    )
    body = "\n".join(parts)
    # The charset meta keeps the document self-describing (em dashes, curly
    # quotes) when saved or forwarded outside Mailgun's MIME headers.
    return (
        '<!doctype html><html><head><meta charset="utf-8"></head>'
        '<body style="margin:0;padding:0;background:#ffffff">'
        f"{_preheader_html(issue, items)}"
        f'<div style="{_BODY_STYLE}">{body}</div></body></html>'
    )


def render_issue(
    issue: Issue, items: list[Item], unsub_url: str, discuss_url: str | None = None,
) -> tuple[str, str, str]:
    """Return (subject, text, html) for an issue + a recipient's unsubscribe URL
    (and their comments link, when they have one)."""
    subject = issue.subject or "AI News digest"
    return (
        subject,
        render_issue_text(issue, items, unsub_url, discuss_url=discuss_url),
        render_issue_html(issue, items, unsub_url, discuss_url=discuss_url),
    )


def _discuss_url_for(issue: Issue, subscriber_id) -> str | None:
    """One subscriber's comments link, or None. Never raises: it is built
    inside the broadcast loop, and a fault here must cost that reader the
    line, never the morning's send."""
    try:
        from ai_news import comments

        return comments.discuss_url(issue, subscriber_id)
    except Exception as exc:  # noqa: BLE001 — the send must go on
        logger.warning("No comments link for one recipient of issue %s: %s",
                       issue.id, type(exc).__name__)
        return None


async def _ordered_items(session: AsyncSession, issue: Issue) -> list[Item]:
    return (
        await session.execute(
            select(Item)
            .where(Item.issue_id == issue.id)
            .options(selectinload(Item.source))
            .order_by(Item.position)
        )
    ).scalars().all()


async def _override_recipients(
    session: AsyncSession, address: str
) -> list[tuple[str, str, object]]:
    """Build the (email, unsubscribe_token, subscriber_id) list for a single
    override address.

    Reuses the real subscriber's token if one exists (so the unsubscribe link
    works, and so does the comments link), otherwise a synthetic token and no
    subscriber — fine for a maintainer test send.
    """
    from integuide.email import normalize_email

    sub = (
        await session.execute(
            select(Subscriber).where(
                Subscriber.email_normalized == normalize_email(address),
                # A maintainer test send is a *digest* email — reuse the digest
                # membership's token, not a raw-feed row's, so the unsubscribe
                # link in the test stops the right list.
                Subscriber.list_key == SubscriberList.DIGEST,
            )
        )
    ).scalars().first()
    token = sub.unsubscribe_token if sub else PREVIEW_TOKEN
    return [(address, token, sub.id if sub else None)]


async def suppress_if_undeliverable(session: AsyncSession, email: str) -> bool:
    """After a failed send: suppress the subscriber when the stored address
    itself is syntactically invalid — it can NEVER deliver.

    Mailgun 400s such an address on every attempt, and because the message is
    never accepted no bounce event ever fires, so the deliverability webhook
    never suppresses it — the broadcast retries it daily forever (an invalid
    ``user..name@gmail.com`` signup looped as a daily ``Send failed`` from
    2026-07-20 until this landed). A valid-format address that failed is left
    alone (plausibly transient; permanent failures there arrive as webhook
    bounce events).

    Matches rows by the exact stored ``email``, NOT ``email_normalized`` —
    Gmail normalization strips dots, so an invalid ``a..b@gmail.com`` shares a
    normalized form with a perfectly deliverable ``a.b@gmail.com`` row that
    must not be caught in the sweep. Suppression spans every list membership
    of that literal address (undeliverability is a property of the address).
    Best-effort: an error here must not abort a broadcast mid-send (partial
    deliveries are already out). Returns True if anything was suppressed.
    """
    from integuide.email import is_valid_email_format

    from ai_news.events import record_subscriber_event
    from ai_news.models import SubscriberEventType

    if is_valid_email_format(email):
        return False
    try:
        # SAVEPOINT: on Postgres a failed statement poisons the whole
        # transaction, so catching the exception alone isn't best-effort — the
        # broadcast's own SENT write would then fail AFTER delivery and the
        # next tick would re-send to everyone (2026-11-07 audit, SUB-7).
        async with session.begin_nested():
            subs = (
                await session.execute(
                    select(Subscriber).where(Subscriber.email == email)
                )
            ).scalars().all()
            active = [s for s in subs if s.status != SubscriberStatus.UNSUBSCRIBED]
            if not active:
                return False
            now = datetime.now(timezone.utc)
            for s in active:
                s.status = SubscriberStatus.UNSUBSCRIBED
                s.unsubscribed_at = now
            anchor = next(
                (s for s in active if s.list_key == SubscriberList.DIGEST), active[0]
            )
            await record_subscriber_event(
                session,
                subscriber=anchor,
                event=SubscriberEventType.BOUNCED,
                source="send-invalid-address",
                meta={
                    "email": email,
                    "reason": "invalid address format — Mailgun rejects it on every send",
                    "lists": sorted(s.list_key for s in active),
                },
            )
        logger.warning(
            "Suppressed undeliverable address %s (invalid format, %d membership(s))",
            mask_email(email), len(active),
        )
        return True
    except Exception:
        logger.exception("Could not suppress undeliverable address %s", mask_email(email))
        return False


async def refresh_issue_columns(session: AsyncSession, issue: Issue) -> None:
    """Re-read ``issue``'s columns from the DB, leaving deferred ones alone.

    A bare ``session.refresh`` UNLOADS a deferred column (``preview_email``),
    and the next plain read of it is a lazy load — ``MissingGreenlet`` under
    asyncio. Naming the non-deferred columns keeps whatever was loaded.
    """
    from sqlalchemy import inspect as sa_inspect

    keys = [p.key for p in sa_inspect(Issue).column_attrs if not p.deferred]
    await session.refresh(issue, attribute_names=keys)


# pg_try_advisory_xact_lock's two-int form: a fixed namespace ("AINF") plus
# 32 bits of the issue's UUID, so this lock can't collide with any other
# advisory lock on the shared cluster.
_SEND_LOCK_NAMESPACE = 0x41494E46


async def try_lock_issue_for_send(session: AsyncSession, issue: Issue) -> bool:
    """Take the per-issue "finalize or broadcast in progress" lock, or say
    another run holds it. Call it BEFORE any revise of ``issue``.

    ``send_issue``'s compare-and-set stops a second BROADCAST, but not a
    second REVISE: two finalizes of one reply (a manual ``--finalize`` beside
    a tick), or the panel's send_all beside a finalize mid-revise, each ran
    the editor, and the loser's write — waiting on the winner's row lock —
    then landed on the already-SENT row, so the archive showed an edition no
    subscriber got (2026-11-07 audit, ISSUE-1 review). A transaction-scoped
    advisory lock: released at the caller's next commit — ``finalize_issue``
    commits right after the revise, so a later holder finds the reply already
    processed and cannot revise it again. Never blocks; a loser skips and the
    next tick retries. SQLite (the suite) has no advisory locks: always True.
    """
    conn = await session.connection()
    if conn.dialect.name != "postgresql":
        return True
    key = int.from_bytes(issue.id.bytes[:4], "big", signed=True)
    got = (
        await session.execute(
            text("SELECT pg_try_advisory_xact_lock(:ns, :key)"),
            {"ns": _SEND_LOCK_NAMESPACE, "key": key},
        )
    ).scalar_one()
    return bool(got)


async def send_issue(
    session: AsyncSession,
    issue: Issue,
    *,
    client=None,
    dry_run: bool = False,
    recipient_override: str | None = None,
    mark_sent: bool = True,
    subject_prefix: str = "",
) -> int:
    """Send ``issue`` and return the recipient count.

    By default sends to every active subscriber and marks the issue ``SENT``.
    Overrides for the ops panel / review loop:

    - ``recipient_override`` — send only to this one address (a maintainer test
      send). The issue is **not** marked sent (pass ``mark_sent``) so the real
      broadcast can still happen later.
    - ``subject_prefix`` — prepended to the email subject line only (e.g.
      ``"[staging test] "``); the stored issue subject is untouched.
    - ``mark_sent`` — when False, deliver without flipping status/sent_at/
      recipient_count (used by test sends).

    With Mailgun unconfigured, MailgunClient logs instead of sending (dev
    fallback). ``dry_run`` renders but sends nothing.

    A broadcast (``mark_sent`` and no override) where **every** delivery fails
    raises :class:`DigestDeliveryError` instead of marking the issue SENT;
    partial failure marks SENT with ``recipient_count`` = actual deliveries.
    """
    from integuide.email import MailgunClient
    from ai_news.models import IssueStatus

    if not dry_run:
        # After a restore no edition goes to anyone, test sends included,
        # until a person removes the hold (ai_news/restore_hold.py).
        refuse_while_held(f"the {issue.run_date} edition")

    if client is None:
        client = MailgunClient()

    items = await _ordered_items(session, issue)

    if recipient_override:
        recipients = await _override_recipients(session, recipient_override)
    else:
        subscribers = (
            await session.execute(
                select(Subscriber).where(
                    Subscriber.status == SubscriberStatus.ACTIVE,
                    # The digest broadcast goes to the digest list only — the
                    # raw-feed list gets its own send (ai_news.raw_feed).
                    Subscriber.list_key == SubscriberList.DIGEST,
                )
            )
        ).scalars().all()
        recipients = [(s.email, s.unsubscribe_token, s.id) for s in subscribers]

    # Claim the broadcast BEFORE the first email (2026-11-07 audit, ISSUE-1):
    # a compare-and-set on the row, not a read of the in-memory status. Every
    # route here (finalize, --send, the panel's send_all) used to check SENT
    # on its own earlier read and stamp it after the loop, so two of them
    # running at once (a manual finalize or send_all beside a timer — the
    # flock binds only the two finalize units) both broadcast. On Postgres a
    # second claimant blocks on this row's lock until the winner commits, then
    # matches nothing; the winner's caller commits right after delivery.
    #
    # The claim is also where ux_issues_live_run_date bites: an issue that
    # isn't already the day's live row (ASSEMBLED: send_all's crashed-preview
    # rescue, --send) can't become SENT beside another IN_REVIEW/SENT edition.
    claim_reverts: dict | None = None
    if not dry_run and mark_sent:
        if issue.status != IssueStatus.IN_REVIEW:
            await refuse_if_day_is_live(session, issue, "the broadcast")
        claim_reverts = {"status": issue.status, "sent_at": issue.sent_at}
        try:
            claim = await session.execute(
                update(Issue)
                # Never an EXPIRED one either: a hold that ended unsent has
                # given its items back, so there is no edition left to send.
                .where(
                    Issue.id == issue.id,
                    Issue.status.notin_([IssueStatus.SENT, IssueStatus.EXPIRED]),
                )
                .values(status=IssueStatus.SENT, sent_at=datetime.now(timezone.utc))
                .execution_options(synchronize_session=False)
            )
        except IntegrityError:
            # A concurrent writer made the day live after the check above.
            raise duplicate_edition_error(issue, "the broadcast") from None
        if claim.rowcount != 1:
            await refresh_issue_columns(session, issue)
            logger.warning(
                "Issue %s was already SENT by another run, or has expired "
                "(status=%s) — sending nothing", issue.run_date, issue.status,
            )
            return 0

    sent = 0
    failed = 0
    for email, token, subscriber_id in recipients:
        subject, text, html_body = render_issue(
            issue, items, unsubscribe_url(token), _discuss_url_for(issue, subscriber_id),
        )
        subject = f"{subject_prefix}{subject}"
        # RFC 8058 one-click unsubscribe headers — Gmail/Yahoo bulk-sender
        # requirements, and the native "Unsubscribe" button in mail clients.
        # Mailbox providers POST only on explicit user action (unlike security
        # scanners prefetching body links), so this is the scanner-safe channel.
        # Skipped for the synthetic "preview" token (a maintainer test send
        # with no matching subscriber — the POST would be a pointless no-op).
        # The angle brackets are RFC 2369 syntax, not decoration.
        unsub_headers = (
            {
                "List-Unsubscribe": f"<{unsubscribe_url(token)}>",
                "List-Unsubscribe-Post": "List-Unsubscribe=One-Click",
            }
            if token != PREVIEW_TOKEN
            else None
        )
        if not dry_run:
            try:
                # Multipart: the HTML part carries the hyperlinked headlines;
                # the text part is the fallback for clients that prefer it.
                result = await client.send(
                    to=email, subject=subject, text=text, html=html_body,
                    reply_to=config.DIGEST_REPLY_TO or None,
                    headers=unsub_headers,
                )
            except Exception as exc:
                logger.warning("Send failed for %s: %s", mask_email(email), exc)
                failed += 1
                if not recipient_override:
                    await suppress_if_undeliverable(session, email)
                continue
            # None from a configured client = API-level non-delivery; see
            # monitoring.delivery_failed for the single reading of that contract.
            if delivery_failed(client, result):
                logger.warning("Send failed for %s: Mailgun API error", mask_email(email))
                failed += 1
                if not recipient_override:
                    await suppress_if_undeliverable(session, email)
                continue
        sent += 1

    if failed and not recipient_override:
        # ERROR (not the per-recipient WARNINGs) so partial delivery surfaces
        # in journalctl --priority=err and the alert-email log tail.
        logger.error(
            "Issue %s: delivered %d/%d recipient(s); %d send(s) failed",
            issue.run_date, sent, len(recipients), failed,
        )
    if recipients and sent == 0 and not dry_run and mark_sent and not recipient_override:
        # Total failure: leave the issue in its pre-send status (retryable) and
        # propagate. Partial failure still marks SENT below — with no
        # per-recipient send log, a retry would double-send to the majority
        # that did receive it — but with an honest recipient_count. The claim
        # is undone here rather than left to the caller's rollback, so a
        # caller that catches the error and commits can't publish an unsent
        # edition as SENT.
        if claim_reverts is not None:
            await session.execute(
                update(Issue)
                .where(Issue.id == issue.id)
                .values(**claim_reverts)
                .execution_options(synchronize_session=False)
            )
        raise DigestDeliveryError(
            f"Issue {issue.run_date}: 0/{len(recipients)} deliveries succeeded; "
            "issue NOT marked sent — fix Mailgun and re-run the send"
        )

    if not dry_run and mark_sent:
        issue.status = IssueStatus.SENT
        issue.recipient_count = sent
        issue.sent_at = datetime.now(timezone.utc)
        await session.flush()
        # The rows behind the cards + ICYMI entries + release lines leave the
        # candidate pools with the send (they are display snapshots, never issue items): left
        # SCORED they were re-listed as candidates the next morning and in the
        # reviewer's appendices for the rest of the window (2026-09-17).
        # Best-effort under a SAVEPOINT, like every other post-delivery extra:
        # the emails are already out, so an exception here would roll the
        # SENT stamp back and the next finalize tick would re-broadcast to
        # everyone who already has it. Pool bookkeeping is never worth that;
        # the standing pool filter (assemble.exclude_sent_snapshots) covers
        # the rows a failed sweep leaves SCORED.
        try:
            async with session.begin_nested():
                from ai_news.pipeline.assemble import mark_carded_items_included

                await mark_carded_items_included(session, issue)
        except Exception:
            logger.exception(
                "Issue %s: marking the card/ICYMI rows INCLUDED failed; the issue "
                "is SENT regardless", issue.run_date,
            )
            from ai_news.anomalies import note_anomaly

            note_anomaly(
                "send",
                "the rows behind the sent edition's cards/ICYMI entries could not "
                "be retired from the pools — they may re-list for the window",
            )
        # Funding and Fellowships' SENT stamps (docs/funding.md): the rows this
        # edition listed are announced / reminded. Its own SAVEPOINT for the
        # same reason as the sweep above; a failure leaves the rows unstamped,
        # so they are selected again tomorrow (a repeat line, never a lost one).
        if issue.funding:
            try:
                async with session.begin_nested():
                    from ai_news import funding

                    await funding.mark_listed(session, issue)
            except Exception:
                logger.exception(
                    "Issue %s: stamping the funding rows failed; the issue is SENT "
                    "regardless", issue.run_date,
                )
                from ai_news.anomalies import note_anomaly

                note_anomaly(
                    "send",
                    "the sent edition's funding lines could not be stamped as listed "
                    "— tomorrow's edition may list them again",
                )
    logger.info(
        "Issue %s delivered to %d recipient(s) (dry_run=%s, override=%s, marked_sent=%s)",
        issue.run_date, sent, dry_run, bool(recipient_override), mark_sent and not dry_run,
    )
    return sent
