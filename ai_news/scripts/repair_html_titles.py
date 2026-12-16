"""Repair item titles that carry a blog index's date/category strapline.

Until 2026-09-10 the ``html`` adapter flattened a whole card into the title when
the anchor held no heading — anthropic.com's list rows are ``<time> + category
<span> + title <span>`` — so items ingested from those rows shipped headlines
like ``"Sep 9, 2026 Alignment An alignment assessment of recent cybersecurity
incidents"`` (in editions back to June 2026: the archive and every check-in
that re-links the story read ``Item.title``). The parser is fixed; this script
fixes the rows already stored.

It never guesses the split (categories are one to three words — "Alignment",
"Societal Impacts", "Frontier Red Team"): for every ``html``-source item whose
title starts with a ``Mon D, YYYY`` date it fetches the post's own page and
adopts its ``<h1>`` (else its og:title / ``<title>``) ONLY when the stored
title ends with it AND what comes off is exactly that date plus one to three
words — a chatty first ``<h1>`` ("Anthropic") must never truncate a headline to
a nav word. Anything else is reported and left alone.

Editions also SNAPSHOT titles as JSON at write time (``Issue.checkins``,
``quick_takes``, ``icymi``, ``draft_snapshot``) and render them verbatim, so a
June story's strapline lives on in a July "30 Days On" — the same walk repairs
every ``{"title", "url"}`` entry there against the repaired item.

Dry-run by default; ``--apply`` writes. Reads ``DATABASE_URL`` from ``.env`` like
every other script, so run it from the project root (on the droplet:
``sudo -u ainews bash -lc 'cd /home/ainews/mono/ai_news && .venv/bin/python
scripts/repair_html_titles.py --apply'``).
"""

from __future__ import annotations

import argparse
import asyncio
import html as html_mod
import logging
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# The pre-deploy runbook runs a copy of this file from /tmp with the project
# root as cwd — `python /tmp/x.py` puts /tmp on the path, never the cwd.
# Appended (not first) so it can't shadow the checkout.
sys.path.append(os.getcwd())

from sqlalchemy import or_, select  # noqa: E402

from ai_news import config, db  # noqa: E402
from ai_news.models import Issue, Item, Source, SourceType  # noqa: E402
from ai_news.pipeline.itemops import _page_quote_text  # noqa: E402
from ai_news.sources.base import get_with_retry, strip_html  # noqa: E402
from ai_news.sources.html import _FETCH_TIMEOUT, _USER_AGENT  # noqa: E402

logging.basicConfig(level=logging.WARNING)

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_DATE_PREFIX_RE = re.compile(rf"^(?:{'|'.join(_MONTHS)}) \d{{1,2}}, \d{{4}} \S")
# What a repair may remove: the date + one to three category words, nothing else.
_STRAPLINE_RE = re.compile(rf"^(?:{'|'.join(_MONTHS)}) \d{{1,2}}, \d{{4}}(?: \S+){{1,3}} $")
_SNAPSHOT_COLUMNS = ("checkins", "quick_takes", "icymi", "draft_snapshot")
_H1_RE = re.compile(r"<h1\b[^>]*>(.*?)</h1>", re.S | re.I)


def _norm(text: str) -> str:
    return " ".join(html_mod.unescape(text).split())


def page_titles(page: str) -> list[str]:
    """The page's own headline candidates, best first: the <h1> (what the
    index's title span repeats), then the meta title the reply-link reader
    uses (og:title / twitter:title, else a site-suffix-trimmed <title>) — an
    og:title can be a rewritten short form, so it ranks second."""
    h1 = _H1_RE.search(page)
    raw = [strip_html(h1.group(1), max_len=300) if h1 else "", _page_quote_text(page, title_fallback=True)[0]]
    out: list[str] = []
    for t in (_norm(r) for r in raw):
        if t and t not in out:
            out.append(t)
    return out


def repaired_title(stored: str, candidates: list[str]) -> str | None:
    """The page headline the stored title is a prefixed copy of, or None.

    Pure (tested): accepts a candidate only when the stored title ENDS with it
    and what precedes it is exactly a date plus one to three words — so a
    page whose first <h1> is a nav word ("Anthropic") that happens to end the
    headline can't truncate it, and "ssessment" is no suffix of "assessment".
    """
    s = _norm(stored)
    for c in candidates:
        if c and len(c) < len(s) and s.endswith(c) and _STRAPLINE_RE.match(s[: -len(c)]):
            return c
    return None


def repair_snapshots(value, titles: dict[str, str]) -> tuple[object, int]:
    """Rewrite every ``{"title", "url"}`` entry in a JSON snapshot whose title
    is a strapline-prefixed copy of the repaired item title for that url.
    Returns (new value, rewrites) — a fresh structure, so the ORM sees a change.
    """
    n = 0
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            new_v, m = repair_snapshots(v, titles)
            out[k] = new_v
            n += m
        title, url = out.get("title"), out.get("url")
        if isinstance(title, str) and isinstance(url, str) and _DATE_PREFIX_RE.match(title):
            fixed = repaired_title(title, [titles.get(url, "")])
            if fixed:
                out["title"] = fixed
                n += 1
        return out, n
    if isinstance(value, list):
        items = [repair_snapshots(v, titles) for v in value]
        return [v for v, _ in items], sum(m for _, m in items)
    return value, 0


async def _fetch_page(url: str) -> str:
    resp = await get_with_retry(url, timeout=_FETCH_TIMEOUT, user_agent=_USER_AGENT)
    return resp.text


async def repair(session, *, apply: bool, fetch=_fetch_page) -> tuple[int, int]:
    """Repair every date-prefixed title in ``session``; returns (fixed, skipped).

    ``fetch`` reads a post page (injected by tests). Writes only with ``apply``
    and leaves the commit to the caller.
    """
    # Coarse SQL prefilter (works on SQLite and Postgres alike — prod holds
    # tens of thousands of items), then the exact regex in Python. Only
    # html-source items: the one population the bug produced, so no title
    # shape can send a fetch at an arbitrary third-party URL.
    coarse = (
        select(Item)
        .join(Source, Item.source_id == Source.id)
        .where(Source.type == SourceType.HTML)
        .where(or_(*(Item.title.like(f"{m} %") for m in _MONTHS)))
    )
    rows = [
        it
        for it in (await session.execute(coarse)).scalars()
        if _DATE_PREFIX_RE.match(it.title or "")
    ]
    print(f"{len(rows)} item(s) with a date-prefixed title")
    fixed = skipped = 0
    repaired: dict[str, str] = {}
    for it in rows:
        try:
            candidates = page_titles(await fetch(it.url))
        except Exception as e:  # unreadable page: report, never guess
            skipped += 1
            print(f"  SKIP  {it.url}\n        fetch failed: {type(e).__name__}: {str(e)[:100]}")
            continue
        new = repaired_title(it.title, candidates)
        if new is None:
            skipped += 1
            print(f"  SKIP  {it.url}\n        stored: {it.title!r}\n        page:   {candidates!r}")
            continue
        fixed += 1
        print(f"  {'FIX ' if apply else 'WOULD'} {it.url}\n        {it.title!r}\n     -> {new!r}")
        if apply:
            it.title = new
        repaired[it.url] = new

    # Snapshots: an item repaired now OR on an earlier run (its title is
    # already clean, so it isn't in `rows`) — resolve the entries' urls.
    urls = set(repaired)
    for issue in (await session.execute(select(Issue))).scalars():
        for col in _SNAPSHOT_COLUMNS:
            for t, u in _entries(getattr(issue, col)):
                if _DATE_PREFIX_RE.match(t) and u not in urls:
                    urls.add(u)
    clean = {
        it.url: it.title
        for it in (await session.execute(select(Item).where(Item.url.in_(urls - set(repaired))))).scalars()
        if not _DATE_PREFIX_RE.match(it.title or "")
    } if urls - set(repaired) else {}
    titles = {**clean, **repaired}
    snap = 0
    for issue in (await session.execute(select(Issue))).scalars():
        for col in _SNAPSHOT_COLUMNS:
            value = getattr(issue, col)
            if value is None:
                continue
            new_value, n = repair_snapshots(value, titles)
            if n:
                snap += n
                print(f"  {'FIX ' if apply else 'WOULD'} issue {issue.run_date} {col}: {n} snapshot title(s)")
                if apply:
                    setattr(issue, col, new_value)
    if snap:
        print(f"{snap} snapshot title(s) {'fixed' if apply else 'to fix'}")
    return fixed, skipped


def _entries(value) -> list[tuple[str, str]]:
    """Every (title, url) pair of string type in a JSON snapshot."""
    out: list[tuple[str, str]] = []
    if isinstance(value, dict):
        t, u = value.get("title"), value.get("url")
        if isinstance(t, str) and isinstance(u, str):
            out.append((t, u))
        for v in value.values():
            out.extend(_entries(v))
    elif isinstance(value, list):
        for v in value:
            out.extend(_entries(v))
    return out


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--apply", action="store_true", help="write the repairs (default: dry-run)")
    args = ap.parse_args()

    config.require_database()
    db.init_db()
    async with db.get_session_factory()() as session:
        fixed, skipped = await repair(session, apply=args.apply)
        if args.apply:
            await session.commit()
    await db.dispose_db()
    print(f"{'fixed' if args.apply else 'would fix'} {fixed}, skipped {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
