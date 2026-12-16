"""Public 'Our sources' page — the `sources` feature.

A transparency page that lists what the daily digest actually checks: the RSS /
forum / newsletter sources (grouped by editorial category) and the X / Twitter
accounts we follow, plus a note about the broader web search and prediction-
market monitoring behind every edition.

Built from the **seed definitions** (``sources.seed.SEED_SOURCES`` +
``sources.x_seed.X_ACCOUNTS``), *not* the live ``Source`` table, on purpose:

- the seeds are the curated source-of-truth checked into the repo, so the page is
  complete even on a DB where the opt-in X accounts (``setup_x_sources.py``) were
  never seeded — a DB-driven page would show zero Twitter accounts there;
- it lets us link each source's human homepage (derived from its feed URL) rather
  than the raw ``…/feed.xml`` the ingest pipeline stores;
- it needs no DB round-trip and renders as a pure function (easy to test).

Routes:
- ``GET /sources``  server-rendered list of every source we monitor
"""

from __future__ import annotations

from urllib.parse import urlparse

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from ai_news import config
from ai_news.features import register_feature
from ai_news.models import SourceType
from ai_news.sources.seed import CATEGORY_ORDER, SEED_SOURCES, SOURCE_ORG_LABELS
from ai_news.sources.x_seed import X_ACCOUNTS, X_ORG_ACCOUNTS
from server import templates

router = APIRouter()


def _homepage(feed_url: str | None) -> str:
    """A source's human homepage, derived from its feed URL (``…/feed`` → site root).

    RSS seeds store machine *feed* URLs (``https://metr.org/feed.xml``); a reader
    wants the site itself, so we collapse to ``scheme://host/``. This is correct
    only because every RSS seed's feed lives on the source's *own* domain — an
    invariant locked by ``test_real_seed_homepages_are_clean``. A future feed
    hosted on an aggregator (feedburner, a shared substack host, …) would derive a
    wrong homepage and should carry its real site URL some other way. Returns ``#``
    for anything that isn't a normal http(s) URL.
    """
    parsed = urlparse(feed_url or "")
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}/"
    return "#"  # not a normal http(s) URL — render a dead link, never a feed-only path


def _validated(url: str | None) -> str:
    """Pass an http(s) URL through unchanged; collapse anything else to a dead ``#``."""
    parsed = urlparse(url or "")
    return url if parsed.scheme in ("http", "https") and parsed.netloc else "#"


def _display_url(spec: dict) -> str:
    """Reader-facing link for one source row.

    Plain RSS rows store a machine *feed* URL → show the site root
    (``_homepage``). Everything else — ``html`` rows, ``web_search`` rows, and
    RSS rows whose feed lives in ``config.feed_url`` — already carries a human
    page in ``url`` (e.g. ``anthropic.com/news`` vs ``…/research``), so link
    straight to it; that's what keeps the three Anthropic blogs pointing at
    *distinct* pages, not one root.
    """
    cfg = spec.get("config") or {}
    if str(spec.get("type")) == str(SourceType.RSS) and not cfg.get("feed_url"):
        return _homepage(spec.get("url"))
    return _validated(spec.get("url"))


def rss_groups() -> list[tuple[str, list[tuple[str, str]]]]:
    """``[(category_label, [(name, link_url), …]), …]`` from the seed list.

    Only categorised seeds are listed (the uncategorised general ``web_search``
    pseudo-source powers the 'wide net' note instead). **Sections** are emitted in
    the canonical ``seed.CATEGORY_ORDER`` (so a source's editorial category, not
    its physical position in ``SEED_SOURCES``, decides its section); rows **within**
    a section follow ``SEED_SOURCES`` order.

    Rows tagged with an ``org`` (a company whose blogs we poll across several seed
    rows — the three Anthropic blogs, Google's, Microsoft's, NVIDIA's) collapse to
    one entry per company, linking to the company's main page (``SOURCE_ORG_LABELS``).
    So the public page lists each company once however many of its blogs we read.

    Conversely, a row carrying ``display_rows`` (one grouped scout that we'd rather
    show as several named lines — the Chinese-labs search) expands into one entry
    per ``(name, link)`` it lists. Both are display-only: polling is unchanged.
    """
    by_label: dict[str, list[tuple[str, str]]] = {}
    seen_orgs: set[str] = set()
    for spec in SEED_SOURCES:
        label = spec.get("category")
        if not label:
            continue
        rows = by_label.setdefault(label, [])
        org = spec.get("org")
        if org:
            if org in seen_orgs:
                continue  # this company is already represented by its first blog
            seen_orgs.add(org)
            rows.append(SOURCE_ORG_LABELS[org])
        elif spec.get("display_rows"):
            rows.extend(spec["display_rows"])  # one scout shown as several labs
        else:
            rows.append((spec["name"], _display_url(spec)))
    # Emit in canonical category order; any stray label not in CATEGORY_ORDER
    # (shouldn't happen) falls to the end in first-seen order so it's never lost.
    ordered = [c for c in CATEGORY_ORDER if c in by_label]
    ordered += [c for c in by_label if c not in CATEGORY_ORDER]
    return [(label, by_label[label]) for label in ordered]


def x_accounts() -> list[tuple[str, str]]:
    """``[(name, profile_url), …]`` for the enabled individual X accounts.

    Uses ``X_ACCOUNTS`` (the enabled people) only — the adversarial accounts in
    ``X_ACCOUNTS_DISABLED`` are deliberately not advertised publicly.
    """
    return [(name, f"https://x.com/{handle}") for handle, name in X_ACCOUNTS]


def x_org_accounts() -> list[tuple[str, str]]:
    """``[(name, profile_url), …]`` for the official lab / company X accounts."""
    return [(name, f"https://x.com/{handle}") for handle, name in X_ORG_ACCOUNTS]


@router.get("/sources", response_class=HTMLResponse)
async def sources_page():
    # One combined X list — official lab/company accounts first, then individuals.
    body = templates.render_sources_page(rss_groups(), x_org_accounts() + x_accounts())
    return HTMLResponse(
        templates.page_shell(
            "Sources · Integuide AI News",
            body,
            description=(
                "The forums, organisations, newsletters, and X accounts the "
                "Integuide AI News digest checks every day — plus the broader web "
                "search and prediction-market monitoring behind each edition."
            ),
            active="sources",
            canonical=f"{config.APP_BASE_URL}/sources",
        )
    )


register_feature("sources", router)
