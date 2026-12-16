"""The monthly selection audit: what the pipeline chose NOT to run, and
whether that is drifting.

Everything else that watches the editorial loop looks at the stories that
were PLACED. The maintainer reviews each preview, the weekly retro reads those
reviews, and the check-in writer grades past editions in hindsight: all
precision. Nothing measured recall, the ~400-500 items a day the scorer drops
or the editor passes over, so a prompt, model or source change that quietly
narrowed selection never showed in an edition (2026-10-25: the weekly retro
had landed ~97 prompt commits in three months, each adding rules from what
the maintainer saw, with nothing pushing back on what they didn't).

This module builds that evidence from the DB alone (no LLM, no network).
``GET /admin/api/selection-audit`` serves it; the monthly
``ainews-selection-audit`` workflow hands it to Claude, who writes the report
as a GitHub issue and, when the evidence settles a change, opens a PR
(``.claude/commands/selection-audit.md``). Sections:

- ``funnel`` / ``score_histogram`` / ``by_source`` / ``category_mix`` /
  ``models``: this window against the one before it, so drift shows inside a
  single report.
- ``roundup_recall``: every story a roundup newsletter (Transformer Weekly,
  Import AI, ...) covered in the window, with where it ended up in OUR
  funnel. The one outside reference for recall we already hold.
- ``reviewer_changes`` / ``tips``: stories the maintainer added by hand, with
  what our pipeline had made of them: misses they caught.
- ``near_misses``: a seeded random sample of items just under the threshold
  and above-threshold items the editor never ran, each with the scorer's
  stated reason, labelled (B1.., P1..) so the maintainer can judge them by
  replying on the issue.
"""

from __future__ import annotations

import random
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ai_news import config
from ai_news.models import Issue, IssueStatus, Item, ItemStatus, LlmUsage, Source
from ai_news.pipeline.assemble import SNAPSHOT_KINDS, edition_footprint, page_kind
from ai_news.pipeline.score import AGED_OUT_REASON
from ai_news.sources.base import to_utc

DEFAULT_DAYS = 28
# The export holds both windows' rows in the web process, so the cap is
# two months a side: ~60k rows at today's ingest.
MIN_DAYS, MAX_DAYS = 7, 60
NEAR_MISS_SAMPLE = 20
# How far under the threshold a dropped item still counts as a near miss.
NEAR_MISS_BAND = 10
# The roundup list leads with the misses; past this many entries the rest
# are counted in the summary but not listed.
ROUNDUP_LIST_MAX = 150
_TOP_VALUES = 8
_TITLE_MAX, _REASON_MAX = 300, 400
_CATEGORY_FIELDS = ("topic", "capability_area", "risk_type", "governance_area", "lab")
# The llm_usage stages that decide what reaches an edition.
SELECTION_STAGES = ("scout", "roundups", "scoring", "tips", "assembly", "revise")

STORY, CARD, ICYMI, RELEASE = "story", "card", "icymi", "release"
RETIRED, PASSED_OVER, BELOW = "retired", "passed_over", "below_threshold"
UNSCORED, PENDING = "unscored", "pending"
RAN = (STORY, CARD, ICYMI, RELEASE)
_MISSES = (BELOW, PASSED_OVER, UNSCORED)

OUTCOMES = {
    STORY: "ran as a story in a sent edition",
    CARD: "ran as a Quick Takes card",
    ICYMI: "ran as an In Case You Missed It entry",
    RELEASE: "listed under Notable AI Releases",
    RETIRED: "scored at/above the threshold, then retired by the editor as already "
             "covered (the same piece ran before, possibly under another URL)",
    PASSED_OVER: "scored at/above the threshold and sat in the editor's pool for the "
                 "whole candidate window without being run",
    BELOW: "scored under the threshold (dropped; or flagged as a quick take but "
           "never carded)",
    UNSCORED: "never got a score (scoring kept failing until it aged out)",
    PENDING: "still in play: inside the candidate window, or in an edition not "
             "yet sent",
}

_ITEM_COLUMNS = (
    Item.id, Item.source_id, Item.url, Item.title, Item.status,
    Item.relevance_score, Item.quick_take, Item.maintainer_pick, Item.issue_id,
    Item.fetched_at, Item.categories, Item.engagement, Item.external_id,
    # A boolean, not the reason text: 28k reasons would be megabytes we only
    # need for the few dozen rows the report lists (fetched by id later).
    (Item.relevance_reason == AGED_OUT_REASON).label("aged_out"),
)


def _clip(text: str | None, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _outcome(row, *, sent_ids: set, kinds: dict[str, str], pool_cutoff: datetime) -> str:
    """Where one item ended up (see ``OUTCOMES``)."""
    threshold = config.RELEVANCE_THRESHOLD
    if row.issue_id is not None:
        return STORY if row.issue_id in sent_ids else PENDING
    # A row behind a sent card / ICYMI entry / release line, or a story a
    # correction withdrew from a sent edition (_snapshot_kinds): matched on
    # any status, because until 2026-09-17 a snapshot's row stayed SCORED, and
    # under any spelling of its page (assemble.page_keys), because the sweep
    # that flips such a row INCLUDED folds spellings too.
    kind = page_kind(kinds, row.url)
    if kind:
        return kind
    if row.status == ItemStatus.INCLUDED:
        # INCLUDED with no issue and no page match (its edition is older
        # than the windows read, say) is still one of those snapshot rows
        # (assemble.mark_carded_items_included); cards are the common case.
        return CARD
    fetched = to_utc(row.fetched_at)
    if row.aged_out or row.relevance_score is None:
        if row.status == ItemStatus.NEW and fetched >= pool_cutoff:
            return PENDING
        return UNSCORED
    if row.status == ItemStatus.DROPPED:
        # The only writers of DROPPED are the scorer (under the threshold),
        # the unscored age-out (handled above) and assembly's already-covered
        # retirement, so an above-threshold DROPPED row was retired.
        return RETIRED if row.relevance_score >= threshold else BELOW
    if fetched >= pool_cutoff:
        return PENDING
    return PASSED_OVER if row.relevance_score >= threshold else BELOW


def _funnel(rows: list, outcomes: dict) -> dict:
    scored = [r for r in rows if r.relevance_score is not None and not r.aged_out]
    counts = Counter(outcomes[r.id] for r in rows)
    return {
        "ingested": len(rows),
        "scored": len(scored),
        "above_threshold": sum(
            1 for r in scored if r.relevance_score >= config.RELEVANCE_THRESHOLD
        ),
        "quick_take_flagged": sum(1 for r in scored if r.quick_take),
        "outcomes": {o: counts.get(o, 0) for o in OUTCOMES},
    }


def _histogram(rows: list) -> dict[str, int]:
    buckets = {f"{lo}-{lo + 9}": 0 for lo in range(0, 90, 10)}
    buckets["90-100"] = 0
    for r in rows:
        if r.relevance_score is None or r.aged_out:
            continue
        lo = min(max(r.relevance_score, 0), 100) // 10 * 10
        buckets["90-100" if lo >= 90 else f"{lo}-{lo + 9}"] += 1
    return buckets


def _source_label(sources: dict, source_id) -> tuple[str, str, str]:
    src = sources.get(source_id)
    if src is None:
        return "(none)", "no source row (tips, reviewer links, editor finds)", ""
    return src.key, src.name, src.type


def _by_source(cur: list, prev: list, outcomes: dict, sources: dict) -> dict:
    def tally(rows: list) -> dict:
        out: dict = {}
        for r in rows:
            t = out.setdefault(r.source_id, {"ingested": 0, "above": 0, "ran": 0})
            t["ingested"] += 1
            if (r.relevance_score or 0) >= config.RELEVANCE_THRESHOLD and not r.aged_out:
                t["above"] += 1
            if outcomes[r.id] in RAN:
                t["ran"] += 1
        return out

    now_t, then_t = tally(cur), tally(prev)
    zero = {"ingested": 0, "above": 0, "ran": 0}
    rows = []
    for sid in set(now_t) | set(then_t):
        key, name, typ = _source_label(sources, sid)
        c, p = now_t.get(sid, zero), then_t.get(sid, zero)
        rows.append({
            "key": key, "name": name, "type": typ,
            "ingested": c["ingested"], "above_threshold": c["above"], "ran": c["ran"],
            "previous": {"ingested": p["ingested"], "above_threshold": p["above"],
                         "ran": p["ran"]},
        })
    rows.sort(key=lambda r: (-r["ingested"], -r["previous"]["ingested"], r["key"]))
    # An enabled source that produced nothing all window is a feed that died
    # quietly, or a source we poll for nothing.
    silent = sorted(
        ({"key": s.key, "name": s.name, "type": s.type,
          "previous_ingested": then_t.get(sid, zero)["ingested"]}
         for sid, s in sources.items() if s.enabled and sid not in now_t),
        key=lambda r: (-r["previous_ingested"], r["key"]),
    )
    return {"sources": rows, "silent": silent}


def _category_mix(cur: list, prev: list, outcomes: dict) -> dict:
    """Category counts for what RAN as a story and for the above-threshold
    pool it was chosen from, this window against the last: the gap between
    the two is the editor's taste, and a shift in either is drift."""
    def counters(rows: list, keep) -> tuple[int, dict[str, Counter]]:
        out = {f: Counter() for f in _CATEGORY_FIELDS}
        kept = [r for r in rows if keep(r)]
        for r in kept:
            cats = r.categories if isinstance(r.categories, dict) else {}
            for f in _CATEGORY_FIELDS:
                if cats.get(f):
                    out[f][str(cats[f])] += 1
        return len(kept), out

    def stories(r) -> bool:
        return outcomes[r.id] == STORY

    def pool(r) -> bool:
        return (r.relevance_score or 0) >= config.RELEVANCE_THRESHOLD and not r.aged_out

    result = {}
    for name, keep in (("stories", stories), ("pool", pool)):
        n_cur, c_cur = counters(cur, keep)
        n_prev, c_prev = counters(prev, keep)
        fields = {}
        for f in _CATEGORY_FIELDS:
            values = [v for v, _ in c_cur[f].most_common(_TOP_VALUES)]
            values += [v for v, _ in c_prev[f].most_common(_TOP_VALUES) if v not in values]
            fields[f] = [
                {"value": v, "current": c_cur[f][v], "previous": c_prev[f][v]}
                for v in values
            ]
        result[name] = {"total": n_cur, "previous_total": n_prev, "fields": fields}
    return result


async def _models(session: AsyncSession, start_date, prev_start_date) -> dict:
    rows = (
        await session.execute(
            select(LlmUsage.run_date, LlmUsage.stage, LlmUsage.model, LlmUsage.cost_usd)
            .where(LlmUsage.run_date >= prev_start_date,
                   LlmUsage.stage.in_(SELECTION_STAGES))
        )
    ).all()
    out: dict[str, dict[str, dict]] = {}
    for r in rows:
        which = "current" if r.run_date >= start_date else "previous"
        m = out.setdefault(r.stage, {}).setdefault(
            r.model, {"current": {"calls": 0, "cost_usd": 0.0},
                      "previous": {"calls": 0, "cost_usd": 0.0}},
        )
        m[which]["calls"] += 1
        m[which]["cost_usd"] += r.cost_usd or 0.0
    return {
        stage: [
            {"model": model,
             **{w: {"calls": v[w]["calls"], "cost_usd": round(v[w]["cost_usd"], 2)}
                for w in ("current", "previous")}}
            for model, v in sorted(models.items(), key=lambda kv: -kv[1]["current"]["calls"])
        ]
        for stage, models in sorted(out.items(), key=lambda kv: SELECTION_STAGES.index(kv[0]))
    }


async def _snapshot_kinds(session: AsyncSession, since_date) -> dict[str, str]:
    """Page key → the kind a page ran as with no item row attached to its
    edition: card / icymi / release from the snapshots of sent editions, and
    story for one a correction has since withdrawn (its row is detached, and
    only ``Issue.corrections`` still says it ran as a story).
    ``assemble.edition_footprint`` (the one walker, keyed by
    ``assemble.page_keys``), read with ``assemble.page_kind``. The footprint's
    kind names are this module's outcome names."""
    kinds: dict[str, str] = {}
    for snapshots in (
        await session.execute(
            # corrections: a story, card, entry or line a correction took
            # down still ran. No items are passed, so the only story pages
            # the walker yields here are the withdrawn ones.
            select(Issue.quick_takes, Issue.icymi, Issue.releases, Issue.corrections).where(
                Issue.status == IssueStatus.SENT, Issue.run_date >= since_date,
            )
        )
    ).all():
        kinds.update(edition_footprint(snapshots, kinds=(STORY, *SNAPSHOT_KINDS)))
    return kinds


def _roundup_recall(cur: list, outcomes: dict, sources: dict) -> tuple[dict, list]:
    """Every story a roundup newsletter carried in the window, and its fate.

    Two ways a roundup story reaches us: a child item the roundup step
    created (source = the newsletter, no ``external_id`` — feed rows always
    carry one), meaning none of our own sources had it; or a row we already
    held that the newsletter corroborated (``engagement.corroborated_by``)."""
    roundups = {sid: s for sid, s in sources.items() if (s.config or {}).get("roundup")}
    names = {s.key: s.name for s in roundups.values()}
    entries = []
    for r in cur:
        corr = r.engagement.get("corroborated_by") if isinstance(r.engagement, dict) else None
        via = [k for k in corr if isinstance(k, str) and k in names] if isinstance(corr, list) else []
        if r.source_id in roundups and r.external_id is None:
            first, our_source = "roundup only", None
            via = [roundups[r.source_id].key, *(k for k in via if k != roundups[r.source_id].key)]
        elif via and r.source_id not in roundups:
            first, our_source = "us", _source_label(sources, r.source_id)[1]
        else:
            continue
        entries.append({
            "id": r.id,
            "newsletters": [names[k] for k in via],
            "title": _clip(r.title, _TITLE_MAX), "url": r.url,
            "heard_first_from": first, "our_source": our_source,
            "score": None if r.aged_out else r.relevance_score,
            "outcome": outcomes[r.id],
        })

    by_first: dict[str, Counter] = {"us": Counter(), "roundup only": Counter()}
    by_newsletter: dict[str, dict] = {}
    for e in entries:
        by_first[e["heard_first_from"]][e["outcome"]] += 1
        for n in e["newsletters"]:
            t = by_newsletter.setdefault(n, {"stories": 0, "ran": 0, "retired": 0})
            t["stories"] += 1
            t["ran"] += e["outcome"] in RAN
            t["retired"] += e["outcome"] == RETIRED
    rank = {o: i for i, o in enumerate((*_MISSES, RETIRED, PENDING, *RAN))}
    entries.sort(key=lambda e: (rank[e["outcome"]], -(e["score"] or 0), e["title"]))
    summary = {
        "newsletters": sorted(names.values()),
        "stories": len(entries),
        "listed": min(len(entries), ROUNDUP_LIST_MAX),
        "by_heard_first_from": {
            k: {o: c.get(o, 0) for o in OUTCOMES} for k, c in by_first.items()
        },
        "by_newsletter": dict(sorted(by_newsletter.items())),
    }
    return summary, entries[:ROUNDUP_LIST_MAX]


async def _reviewer_changes(session: AsyncSession, start_date) -> dict:
    """Stories added or cut in review, from each sent edition's pre-review
    draft. An added story's score says which stage missed it: under the
    threshold = the scorer; above it = the editor."""
    issues = (
        await session.execute(
            select(Issue)
            .where(Issue.status == IssueStatus.SENT, Issue.run_date >= start_date,
                   Issue.draft_snapshot.is_not(None))
            .order_by(Issue.run_date.asc())
            .options(selectinload(Issue.items).selectinload(Item.source))
        )
    ).scalars().all()
    added, cut_urls = [], []
    for issue in issues:
        draft = issue.draft_snapshot if isinstance(issue.draft_snapshot, dict) else {}
        drafted = {d.get("url") for d in draft.get("items") or [] if isinstance(d, dict)}
        final = {it.url for it in issue.items}
        review_at = to_utc(issue.review_sent_at)
        for it in sorted(issue.items, key=lambda i: i.position or 0):
            if it.url in drafted:
                continue
            fetched = to_utc(it.fetched_at)
            added.append({
                "run_date": issue.run_date.isoformat(),
                "title": _clip(it.title, _TITLE_MAX), "url": it.url,
                "source": it.effective_source_name or None,
                "score": it.relevance_score,
                # Held before the preview went out = the pipeline had it and
                # passed; otherwise it arrived with the reply (a source gap).
                "already_ingested": bool(review_at and fetched and fetched < review_at),
            })
        cut_urls += [(issue.run_date.isoformat(), u) for u in drafted - final if u]

    cut = []
    if cut_urls:
        by_url = {
            it.url: it
            for it in (
                await session.execute(
                    select(Item).where(Item.url.in_({u for _, u in cut_urls}))
                    .options(selectinload(Item.source))
                )
            ).scalars()
        }
        for run_date, url in cut_urls:
            it = by_url.get(url)
            cut.append({
                "run_date": run_date, "url": url,
                "title": _clip(it.title, _TITLE_MAX) if it else None,
                "source": (it.effective_source_name or None) if it else None,
                "score": it.relevance_score if it else None,
            })
    return {"editions_with_draft": len(issues), "added": added, "cut": cut}


def _sample(pool: list, k: int, seed: str) -> list:
    pool = sorted(pool, key=lambda r: str(r.id))  # DB order isn't stable
    return random.Random(seed).sample(pool, min(k, len(pool)))


async def build_selection_audit(
    session: AsyncSession,
    *,
    days: int = DEFAULT_DAYS,
    sample_size: int = NEAR_MISS_SAMPLE,
    version: str | None = None,
    now: datetime | None = None,
) -> dict:
    """The selection-audit export (module docstring). Read-only."""
    days = max(MIN_DAYS, min(days, MAX_DAYS))
    sample_size = max(0, min(sample_size, 50))
    now = now or datetime.now(timezone.utc)
    start = now - timedelta(days=days)
    prev_start = start - timedelta(days=days)
    pool_cutoff = now - timedelta(days=config.CANDIDATE_WINDOW_DAYS)
    today = config.editorial_today(now)
    start_date = today - timedelta(days=days - 1)
    prev_start_date = start_date - timedelta(days=days)
    threshold = config.RELEVANCE_THRESHOLD

    sources = {s.id: s for s in (await session.execute(select(Source))).scalars()}
    rows = (
        await session.execute(select(*_ITEM_COLUMNS).where(Item.fetched_at >= prev_start))
    ).all()
    issue_ids = {r.issue_id for r in rows if r.issue_id is not None}
    sent_ids = set(
        (
            await session.execute(
                select(Issue.id).where(Issue.id.in_(issue_ids),
                                       Issue.status == IssueStatus.SENT)
            )
        ).scalars()
    ) if issue_ids else set()
    kinds = await _snapshot_kinds(session, prev_start_date)
    outcomes = {
        r.id: _outcome(r, sent_ids=sent_ids, kinds=kinds, pool_cutoff=pool_cutoff)
        for r in rows
    }
    cur = [r for r in rows if to_utc(r.fetched_at) >= start]
    prev = [r for r in rows if to_utc(r.fetched_at) < start]

    roundup_summary, roundup_stories = _roundup_recall(cur, outcomes, sources)

    tips = [
        {
            "id": r.id, "title": _clip(r.title, _TITLE_MAX), "url": r.url,
            # A tip keeps the row's source when we already held the URL; a
            # tip-created row has none. The tip floors the score, so the
            # scorer's own number is gone, but its reason survives.
            "already_ingested": r.source_id is not None,
            "our_source": _source_label(sources, r.source_id)[1] if r.source_id else None,
            "outcome": outcomes[r.id],
        }
        for r in cur if r.maintainer_pick
    ]

    seed = f"{start_date.isoformat()}..{today.isoformat()}"
    # Tips are listed (with their outcome) under "tips", not sampled here.
    below_pool = [
        r for r in cur if outcomes[r.id] == BELOW and not r.quick_take
        and not r.maintainer_pick
        and threshold - NEAR_MISS_BAND <= r.relevance_score < threshold
    ]
    passed_pool = [r for r in cur if outcomes[r.id] == PASSED_OVER and not r.maintainer_pick]
    below = _sample(below_pool, sample_size, seed)
    passed = _sample(passed_pool, sample_size, seed)

    # The reasons, only for the rows the report lists.
    want = {r.id for r in (*below, *passed)}
    want |= {e["id"] for e in roundup_stories if e["outcome"] in (*_MISSES, RETIRED)}
    want |= {t["id"] for t in tips if t["already_ingested"]}
    reasons: dict[uuid.UUID, str] = {}
    if want:
        reasons = {
            i: r or ""
            for i, r in (
                await session.execute(
                    select(Item.id, Item.relevance_reason).where(Item.id.in_(want))
                )
            ).all()
        }

    def near_miss(label: str, r) -> dict:
        return {
            "label": label, "title": _clip(r.title, _TITLE_MAX), "url": r.url,
            "source": _source_label(sources, r.source_id)[1],
            "score": r.relevance_score, "quick_take": bool(r.quick_take),
            "reason": _clip(reasons.get(r.id), _REASON_MAX),
            "fetched": to_utc(r.fetched_at).date().isoformat(),
        }

    def by_score(rs: list) -> list:
        return sorted(rs, key=lambda r: (-(r.relevance_score or 0), str(r.id)))

    for e in roundup_stories:
        if e["id"] in reasons:
            e["reason"] = _clip(reasons[e["id"]], _REASON_MAX)
    for t in tips:
        if t["already_ingested"] and t["id"] in reasons:
            t["scorer_reason"] = _clip(reasons[t["id"]], _REASON_MAX)
    for e in (*roundup_stories, *tips):
        del e["id"]

    openrouter = bool(config.OPENROUTER_API_KEY)
    return {
        "generated_at": now.isoformat(),
        "version": version,
        "window": {
            "days": days, "start": start.isoformat(), "end": now.isoformat(),
            "previous_start": prev_start.isoformat(),
            "editions_from": start_date.isoformat(), "editions_to": today.isoformat(),
        },
        "config": {
            "relevance_threshold": threshold,
            "candidate_window_days": config.CANDIDATE_WINDOW_DAYS,
            "issue_items": {"min": config.ISSUE_MIN_ITEMS, "target": config.ISSUE_TARGET_ITEMS,
                            "max": config.ISSUE_MAX_ITEMS},
            "quick_takes_max": config.QUICK_TAKES_MAX,
            "releases_max": config.RELEASES_MAX,
            "icymi_max": config.ICYMI_MAX,
            "openrouter_live": openrouter,
            "models": {
                "scoring": config.SCORING_OPENROUTER_MODEL if openrouter else config.SCORING_MODEL,
                "scouts": config.SCOUT_OPENROUTER_MODEL if openrouter else config.SEARCH_MODEL,
                "claude_fallback_scoring": config.SCORING_MODEL,
                "claude_search_tier": config.SEARCH_MODEL,
                "editorial": config.ASSEMBLY_MODEL,
            },
            "assembly_effort": config.ASSEMBLY_EFFORT,
        },
        "outcomes": OUTCOMES,
        "funnel": {"current": _funnel(cur, outcomes), "previous": _funnel(prev, outcomes)},
        "score_histogram": {"current": _histogram(cur), "previous": _histogram(prev)},
        "by_source": _by_source(cur, prev, outcomes, sources),
        "category_mix": _category_mix(cur, prev, outcomes),
        "models": await _models(session, start_date, prev_start_date),
        "roundup_recall": {**roundup_summary, "stories_list": roundup_stories},
        "reviewer_changes": await _reviewer_changes(session, start_date),
        "tips": tips,
        "near_misses": {
            "band": [threshold - NEAR_MISS_BAND, threshold - 1],
            "below_threshold_total": len(below_pool),
            "passed_over_total": len(passed_pool),
            "seed": seed,
            "below_threshold": [near_miss(f"B{i}", r) for i, r in enumerate(by_score(below), 1)],
            "passed_over": [near_miss(f"P{i}", r) for i, r in enumerate(by_score(passed), 1)],
        },
    }
