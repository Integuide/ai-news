#!/usr/bin/env python
"""Seed the database with realistic past editions so the public archive (and the
editor's trend context) have something to show.

The daily pipeline already persists every edition (``Issue`` + ``Item`` with the
``categories`` contract), but a fresh dev DB is empty. This populates a span of
back-dated **sent** issues with categorised items — entirely offline, no LLM, no
network — drawn from a small pool of archetype stories so the category mix is
varied enough to make the trends data meaningful.

Demo content is tagged with a dedicated ``demo_seed`` source, so ``--reset`` can
remove exactly what this script created and nothing else.

Usage:
  python scripts/seed_demo_archive.py                         # uses DATABASE_URL from .env
  python scripts/seed_demo_archive.py --database-url sqlite+aiosqlite:///./demo.db
  python scripts/seed_demo_archive.py --days 14 --reset       # wipe demo data, reseed 14 days

The DB-safety guard in ``ai_news.db`` (create_all) refuses prod-looking DB names,
so this can't scribble into production.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select  # noqa: E402

from ai_news import config, db  # noqa: E402
from ai_news.models import (  # noqa: E402
    Issue,
    IssueStatus,
    Item,
    ItemStatus,
    Source,
    SourceType,
)

DEMO_SOURCE_KEY = "demo_seed"

# Archetype stories spanning the editorial lens (capability / risk / governance), each
# with a realistic categories shape. Instantiated per-day with a unique, date-
# stamped URL + title so each edition reads as its own distinct set of stories.
_ARCHETYPES = [
    {
        "slug": "frontier-coding-sota",
        "title": "{lab} model sets new SWE-bench Verified SOTA on agentic coding",
        "labs": ["OpenAI", "Anthropic", "Google DeepMind"],
        "summary": "A new frontier release reports state-of-the-art results on long-horizon agentic software-engineering tasks, completing multi-step work prior models could not.",
        "score": 88,
        "categories": {"capability_area": "agentic coding", "risk_type": None,
                       "governance_area": None, "lab": None, "topic": "frontier coding benchmarks",
                       "tags": ["benchmarks", "agentic", "frontier models"]},
    },
    {
        "slug": "dangerous-cap-eval",
        "title": "{lab} dangerous-capability eval finds measurable cyber & bio uplift",
        "labs": ["Anthropic", "OpenAI", "UK AISI"],
        "summary": "A published dangerous-capability evaluation reports measurable uplift to non-experts on cyber-offense and bio tasks, alongside the mitigations applied pre-deployment.",
        "score": 92,
        "categories": {"capability_area": None, "risk_type": "cyber misuse",
                       "governance_area": "AISI evaluations", "lab": None, "topic": "dangerous-capability evals",
                       "tags": ["evaluations", "cyber misuse", "bio misuse"]},
    },
    {
        "slug": "aisi-cooperation",
        "title": "UK and US AI Safety Institutes expand joint frontier testing",
        "labs": ["UK AISI", "US AISI"],
        "summary": "The two institutes announced expanded joint pre-deployment safety evaluations of frontier models, sharing methods and aligning on standards.",
        "score": 84,
        "categories": {"capability_area": None, "risk_type": None,
                       "governance_area": "AISI evaluations", "lab": None, "topic": "UK-US AISI cooperation",
                       "tags": ["governance", "AISI", "evaluations"]},
    },
    {
        "slug": "task-horizon",
        "title": "METR-style eval shows {lab} agent extends autonomous task horizon",
        "labs": ["Google DeepMind", "OpenAI", "Anthropic"],
        "summary": "New measurements show the model sustaining longer autonomous multi-step tasks, extending the METR-style task-horizon curve for agentic work.",
        "score": 80,
        "categories": {"capability_area": "task horizon", "risk_type": None,
                       "governance_area": None, "lab": None, "topic": "autonomous task horizon",
                       "tags": ["task horizon", "autonomy", "agentic"]},
    },
    {
        "slug": "deception-finding",
        "title": "Interpretability work surfaces deception signals in {lab} frontier model",
        "labs": ["Anthropic", "Google DeepMind"],
        "summary": "Researchers report interpretability and red-team findings of deceptive and situationally-aware behaviour, studied via control and oversight techniques.",
        "score": 86,
        "categories": {"capability_area": None, "risk_type": "deception",
                       "governance_area": None, "lab": None, "topic": "deception & situational awareness",
                       "tags": ["deception", "interpretability", "alignment"]},
    },
    {
        "slug": "export-controls",
        "title": "New export-control guidance targets advanced AI compute",
        "labs": ["US Government", "EU"],
        "summary": "Updated export-control guidance tightens access to advanced AI accelerators, with implications for compute availability and the capability frontier.",
        "score": 74,
        "categories": {"capability_area": "compute", "risk_type": None,
                       "governance_area": "export controls", "lab": None, "topic": "compute export controls",
                       "tags": ["export controls", "compute", "policy"]},
    },
    {
        "slug": "eu-ai-act",
        "title": "EU AI Act implementation: GPAI code of practice finalised",
        "labs": ["EU"],
        "summary": "Implementation moves forward with a finalised code of practice for general-purpose AI, setting evaluation and transparency expectations for frontier developers.",
        "score": 72,
        "categories": {"capability_area": None, "risk_type": None,
                       "governance_area": "EU AI Act", "lab": None, "topic": "EU AI Act implementation",
                       "tags": ["EU AI Act", "governance", "policy"]},
    },
    {
        "slug": "open-weights",
        "title": "{lab} releases open-weights model with strong reasoning scores",
        "labs": ["Meta", "Mistral", "xAI"],
        "summary": "A new open-weights release posts strong reasoning-benchmark results, reigniting debate over the proliferation risks of capable open models.",
        "score": 70,
        "categories": {"capability_area": "reasoning", "risk_type": "misuse",
                       "governance_area": None, "lab": None, "topic": "open-weights proliferation",
                       "tags": ["reasoning", "open weights", "proliferation"]},
    },
    {
        "slug": "safety-commitments",
        "title": "{lab} updates its frontier safety framework and commitments",
        "labs": ["OpenAI", "Anthropic", "Google DeepMind"],
        "summary": "The lab revised its frontier safety framework, adding capability thresholds and the evaluations that gate further scaling — a test of whether commitments are kept.",
        "score": 77,
        "categories": {"capability_area": None, "risk_type": "loss of control",
                       "governance_area": "safety commitments", "lab": None, "topic": "frontier safety frameworks",
                       "tags": ["safety commitments", "control", "governance"]},
    },
    {
        "slug": "scaling-compute",
        "title": "Report charts continued frontier training-compute scaling",
        "labs": ["Epoch AI"],
        "summary": "A new analysis tracks the continued growth in frontier training compute and what it implies for near-term capability trends.",
        "score": 68,
        "categories": {"capability_area": "scaling", "risk_type": None,
                       "governance_area": None, "lab": None, "topic": "training-compute scaling",
                       "tags": ["scaling", "compute", "frontier models"]},
    },
]


def _build_items_for_day(day_index: int, run_dt: datetime, source_id) -> list[Item]:
    """Pick a rotating subset of archetypes for one edition and instantiate items."""
    # Rotate the start so different days lead with different stories; size 5-8.
    n = 5 + (day_index % 4)
    chosen = [_ARCHETYPES[(day_index + k) % len(_ARCHETYPES)] for k in range(n)]
    date_tag = run_dt.date().isoformat()
    items: list[Item] = []
    for pos, arch in enumerate(chosen):
        lab = arch["labs"][(day_index + pos) % len(arch["labs"])]
        title = arch["title"].format(lab=lab)
        cats = dict(arch["categories"])
        cats["lab"] = cats.get("lab") or lab
        items.append(
            Item(
                source_id=source_id,
                url=f"https://example.test/{arch['slug']}/{date_tag}",
                title=title,
                summary=arch["summary"],
                published_at=run_dt - timedelta(hours=3),
                relevance_score=arch["score"] - (pos % 3) * 2,
                relevance_reason="Demo item — seeded for the archive walkthrough.",
                categories=cats,
                status=ItemStatus.INCLUDED,
                position=pos,
                blurb=arch["summary"],
            )
        )
    return items


async def _get_or_create_demo_source(session) -> Source:
    src = (
        await session.execute(select(Source).where(Source.key == DEMO_SOURCE_KEY))
    ).scalars().first()
    if src is None:
        src = Source(
            key=DEMO_SOURCE_KEY,
            name="Demo (seeded)",
            type=str(SourceType.WEB_SEARCH),
            url="https://example.test",
            enabled=False,  # never ingested from; presentation-only
        )
        session.add(src)
        await session.flush()
    return src


async def _reset_demo(session, source_id) -> int:
    """Delete demo items and the issues that consisted of them."""
    items = (
        await session.execute(select(Item).where(Item.source_id == source_id))
    ).scalars().all()
    issue_ids = {it.issue_id for it in items if it.issue_id is not None}
    for it in items:
        await session.delete(it)
    removed = 0
    for iid in issue_ids:
        issue = (await session.execute(select(Issue).where(Issue.id == iid))).scalars().first()
        if issue is not None:
            await session.delete(issue)
            removed += 1
    await session.flush()
    return removed


async def seed(database_url: str | None, *, days: int, reset: bool) -> None:
    await db.dispose_db()
    db.init_db(database_url)
    await db.create_all()  # dev-guarded; refuses prod-looking DBs

    async with db.session_scope() as session:
        src = await _get_or_create_demo_source(session)

        if reset:
            removed = await _reset_demo(session, src.id)
            print(f"· reset: removed {removed} demo issue(s)")

        # Seeded run_dates follow the editorial calendar, same as real editions.
        today = config.editorial_today()
        created = 0
        for k in range(days):
            run_date = today - timedelta(days=days - 1 - k)
            # Idempotent: skip a day that already has a demo issue.
            existing = (
                await session.execute(
                    select(Issue.id)
                    .join(Item, Item.issue_id == Issue.id)
                    .where(Item.source_id == src.id, Issue.run_date == run_date)
                )
            ).first()
            if existing:
                continue

            run_dt = datetime.combine(run_date, time(13, 0), tzinfo=timezone.utc)
            issue = Issue(
                run_date=run_date,
                status=IssueStatus.SENT,
                sent_at=run_dt,
                recipient_count=120 + k,
            )
            session.add(issue)
            await session.flush()

            items = _build_items_for_day(k, run_dt, src.id)
            for it in items:
                it.issue_id = issue.id
                session.add(it)
            top = items[0]
            # House style: every digest subject starts "Digest: " (config/provider).
            issue.subject = f"Digest: {top.categories.get('topic')} ({run_date.isoformat()})"
            issue.item_count = len(items)
            created += 1

        await session.flush()
        print(f"· seeded {created} new demo edition(s) (window: {days} days)")

        # Second pass: attach a demo "30 Days On" check-in wherever the seeded
        # window contains the exact-anniversary edition (so --days 31+ shows the
        # retrospective section on the archive, like a real mature archive).
        # Covers pre-existing demo editions too, and stays idempotent.
        # DISTINCT on ids only — a bare select(Issue).distinct() dedups over
        # every column, and Postgres has no equality operator for the JSON ones
        # (checkins/draft_snapshot/…), so it 500s there (SQLite tolerated it).
        demo_issue_ids = (
            await session.execute(
                select(Issue.id)
                .join(Item, Item.issue_id == Issue.id)
                .where(Item.source_id == src.id)
                .distinct()
            )
        ).scalars().all()
        demo_issues = (
            await session.execute(select(Issue).where(Issue.id.in_(demo_issue_ids)))
        ).scalars().all()
        by_date = {i.run_date: i for i in demo_issues}
        checked_in = 0
        for i in demo_issues:
            target = by_date.get(i.run_date - timedelta(days=30))
            if target is None or i.checkins:
                continue
            target_items = (
                await session.execute(
                    select(Item)
                    .where(Item.issue_id == target.id)
                    .order_by(Item.position)
                )
            ).scalars().all()
            i.checkins = [{
                "kind": "30d",
                "label": "30 Days On",
                "target_issue_id": str(target.id),
                "target_run_date": target.run_date.isoformat(),
                "items": [
                    {
                        "title": it.title,
                        "url": it.url,
                        # The lead story shows the real shape: the follow-up
                        # link anchored inline on the words it belongs to
                        # ("spans"), mirrored into "links" for the plain-text
                        # email, which can't embed one.
                        "update": (
                            "The story has held up since: follow-up coverage "
                            "confirmed the initial reports."
                            if n == 0 else
                            "No significant developments in the weeks after."
                        ),
                        "spans": [
                            {"t": "The story has held up since: "},
                            {"t": "follow-up coverage confirmed the initial reports.",
                             "u": "https://example.org/demo/follow-up"},
                        ] if n == 0 else [],
                        "links": [{
                            "title": "follow-up coverage confirmed the initial "
                                     "reports.",
                            "url": "https://example.org/demo/follow-up",
                        }] if n == 0 else [],
                    }
                    for n, it in enumerate(target_items)
                ],
            }]
            checked_in += 1
        await session.flush()
        if checked_in:
            print(f"· attached a demo 30-day check-in to {checked_in} edition(s)")

    await db.dispose_db()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--database-url", default=None,
                    help="SQLAlchemy URL (defaults to DATABASE_URL from the env/.env).")
    ap.add_argument("--days", type=int, default=10, help="How many back-dated editions to seed.")
    ap.add_argument("--reset", action="store_true", help="Remove existing demo data first.")
    args = ap.parse_args()
    asyncio.run(seed(args.database_url, days=args.days, reset=args.reset))


if __name__ == "__main__":
    main()
