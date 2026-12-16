"""An edition as the audio reads it: ``Issue`` + its items -> ``Digest``.

The reader's podcast scraped this out of ``/feed.xml``'s HTML. We hold the
rows, so this reads them through the SAME accessors the email and the web
renderers use (``digest._issue_quick_takes``, ``_split_checkin_items``,
``_fmt_source``, …): what the audio speaks is what the edition printed, in the
order it printed it, and a snapshot the renderers refuse is refused here too.

Every URL passes the http(s) allowlist (``digest._href``) on its way in: they
end up as chapter links and in the show notes' HTML, which podcast apps render.
"""

from __future__ import annotations

import re

from ai_news import config
from ai_news.audio.models import (
    Checkin,
    CheckinItem,
    Correction,
    Digest,
    Link,
    QuickTake,
    Release,
    Story,
    Vibes,
)
from ai_news.digest import (
    _X_HANDLE_RE,
    _blurb_entry,
    _checkin_archive_url,
    _checkin_label,
    _checkin_links,
    _checkin_story_title,
    _checkin_update_spans,
    _fmt_source,
    _href,
    _icymi_item,
    _icymi_published,
    _issue_checkins,
    _issue_icymi,
    _issue_quick_takes,
    _issue_releases,
    _quick_take_item,
    _short_author,
    _site_display,
    _split_checkin_items,
    _vibes_entries,
    correction_line,
    issue_corrections,
    x_author_name,
)

# The email subject's house prefix never shows off the email
# (``server.templates.headline`` owns the rule for the web).
_SUBJECT_PREFIX_RE = re.compile(r"(?i)^digest\s*:\s*")


def episode_title(issue) -> str:
    """The edition's headline, as the archive shows it."""
    title = _SUBJECT_PREFIX_RE.sub("", (issue.subject or "").strip()).strip()
    return title or f"AI news, {issue.run_date:%-d %B %Y}"


def _span_links(entry: dict) -> list[Link]:
    """The inline links of a blurb / note / paragraph, as (words, url)."""
    return [
        Link(text=sp["t"].strip(), url=sp["u"])
        for sp in _checkin_update_spans(entry)
        if sp.get("u") and sp["t"].strip()
    ]


def _story(ref: str, item, *, first_published: str | None = None) -> Story:
    entry = _blurb_entry(item)
    return Story(
        ref=ref,
        title=(item.title or "").strip(),
        url=_href(item.url) or "",
        recommended=bool(getattr(item, "recommended", False)),
        first_published=first_published,
        blurb=entry["update"],
        source=_fmt_source(item),
        links=_span_links(entry),
    )


def _quick_take(ref: str, qt: dict) -> QuickTake:
    item = _quick_take_item(qt)
    byline = (qt.get("author") or "").strip()
    handle = _X_HANDLE_RE.fullmatch(byline)
    # A fact or nothing: an X account's display name as the card prints it,
    # else the byline itself when it is a name and not a handle.
    name = x_author_name(item) if handle else _short_author(byline)
    return QuickTake(
        ref=ref,
        quote=(qt.get("quote") or qt.get("title") or "").strip(),
        source=_fmt_source(item),
        handle=handle.group(1) if handle else None,
        author=name or None,
        platform=_site_display(item) or None,
        url=_href(qt.get("url")) or "",
        note=(qt.get("blurb") or "").strip(),
    )


def _checkin(c: dict, start: int, quiet_start: int) -> Checkin:
    significant, quiet = _split_checkin_items(c)
    return Checkin(
        label=_checkin_label(c),
        edition_date=(c.get("target_run_date") or "").strip() or None,
        archive_url=_checkin_archive_url(c),
        significant=[
            CheckinItem(
                ref=f"c{start + i}",
                title=_checkin_story_title(ci),
                url=_href(ci.get("url")) or "",
                since=(ci.get("update") or "").strip(),
                links=[
                    Link(text=(lk.get("title") or lk["url"]).strip(), url=lk["url"])
                    for lk in _checkin_links(ci)
                ],
            )
            for i, ci in enumerate(significant)
        ],
        quiet=[
            CheckinItem(
                ref=f"cq{quiet_start + i}",
                title=_checkin_story_title(ci),
                url=_href(ci.get("url")) or "",
            )
            for i, ci in enumerate(quiet)
        ],
    )


def spoken_edition(issue, items) -> Digest:
    """The edition, section by section, in printed order. ``items`` are the
    issue's stories in position order (``digest._ordered_items``)."""
    checkins: list[Checkin] = []
    n_sig = n_quiet = 1
    for c in _issue_checkins(issue):
        ck = _checkin(c, n_sig, n_quiet)
        # A pre-2026-07-29 entry is one prose blob with no stories: nothing
        # to chapter, and no edition that old is ever built.
        if ck.significant or ck.quiet:
            checkins.append(ck)
            n_sig += len(ck.significant)
            n_quiet += len(ck.quiet)

    entries = _vibes_entries(issue)
    vibes = Vibes(
        paragraphs=[e["update"] for e in entries],
        links=[lk for e in entries for lk in _span_links(e)],
    ) if entries else None

    return Digest(
        id=str(issue.id),
        date=issue.run_date.isoformat(),
        published=issue.sent_at.isoformat() if issue.sent_at else "",
        title=episode_title(issue),
        archive_url=f"{config.APP_BASE_URL}/archive/{issue.id}",
        stories=[_story(f"s{i}", it) for i, it in enumerate(items, 1)],
        releases=[
            Release(
                ref=f"r{i}",
                name=(e.get("name") or "").strip() or e["url"],
                url=_href(e.get("url")) or "",
                kind=str(e.get("kind") or "").strip(),
                note=(e.get("note") or "").strip(),
                thread_url=_href(e.get("thread_url")),
            )
            for i, e in enumerate(_issue_releases(issue), 1)
        ],
        quick_takes=[
            _quick_take(f"q{i}", qt) for i, qt in enumerate(_issue_quick_takes(issue), 1)
        ],
        icymi=[
            _story(f"m{i}", _icymi_item(e), first_published=_icymi_published(e) or None)
            for i, e in enumerate(_issue_icymi(issue), 1)
        ],
        checkins=checkins,
        vibes=vibes,
        corrections=[
            Correction(ref=f"k{i}", text=correction_line(c))
            for i, c in enumerate(issue_corrections(issue), 1)
        ],
    )
