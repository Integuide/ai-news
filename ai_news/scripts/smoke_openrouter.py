#!/usr/bin/env python
"""Live smoke test of the GPT-6 Luna path (OpenRouter): one scout, one scoring group.

Runs the REAL provider methods — ``_search_web_openrouter`` and
``_score_groups_openrouter`` — against OpenRouter with the configured key, and
prints what came back: the scout's rows, the scores, which upstream served each
call, tokens, searches/fetches, and our ledger's cost. It NEVER falls back to
Claude: a Luna failure is reported as a failure (exit 1), so this is the check
for a new key, a new model id, or a changed OpenRouter wire. Costs a few cents.

    cd ai_news && .venv/bin/python scripts/smoke_openrouter.py

Needs ``OPENROUTER_API_KEY`` (env or ``.env``); ``ANTHROPIC_API_KEY`` is not
used. Success looks like ``PASS scout: N rows`` and ``PASS scoring: 3/3 scored``.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_news import config  # noqa: E402
from ai_news.anomalies import drain_anomalies  # noqa: E402
from ai_news.llm import openrouter, pricing  # noqa: E402
from ai_news.llm import provider as P  # noqa: E402
from ai_news.llm.provider import ClaudeProvider, ScoreInput  # noqa: E402

ITEMS = [
    ScoreInput("s1", "Anthropic publishes a new frontier safety evaluation framework",
               "https://www.anthropic.com/research", "A framework for evaluating "
               "dangerous capabilities in frontier models before deployment.", "Anthropic"),
    ScoreInput("s2", "10 best AI tools for writing your resume in 2026",
               "https://example.com/resume-ai", "Our favourite AI resume builders.",
               "Example Blog"),
    ScoreInput("s3", "EU AI Office opens consultation on general-purpose AI code",
               "https://digital-strategy.ec.europa.eu/en/policies/ai-office", "",
               "European Commission"),
]


async def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if not config.OPENROUTER_API_KEY:
        print("FAIL: OPENROUTER_API_KEY is not set (env or ai_news/.env)")
        return 2
    model = config.SCOUT_OPENROUTER_MODEL or config.MODEL_LUNA
    config.SCOUT_OPENROUTER_MODEL = config.SCORING_OPENROUTER_MODEL = model
    prov = ClaudeProvider(api_key=config.ANTHROPIC_API_KEY or "unused-by-this-script")

    async def _no_claude(*_a, **_k):
        raise RuntimeError("the Claude fallback was reached — the Luna call failed")

    prov._score_groups_sync = _no_claude
    served: list[str] = []
    charged: list[float] = []
    estimated: list[float] = []
    real_chat = openrouter.chat

    async def _chat(**kw):
        res = await real_chat(**kw)
        served.append(f"{res.model} via {res.provider}")
        charged.append(float((res.usage or {}).get("cost") or 0.0))
        estimated.append(pricing.compute_cost_usd(model, **openrouter.usage_counts(res.usage)))
        return res

    openrouter.chat = _chat
    ok = True

    print(f"model {model}, effort {config.OPENROUTER_EFFORT}, "
          f"scout budget {config.SCOUT_OPENROUTER_MAX_TOOL_CALLS} steps / "
          f"{config.SCOUT_OPENROUTER_FETCH_MAX_USES} fetches\n")
    since = datetime.now(timezone.utc) - timedelta(days=2)
    t0 = time.monotonic()
    rows = await prov._search_web_openrouter(
        "frontier AI model releases and AI safety evaluations", since, who="the smoke scout")
    took = time.monotonic() - t0
    if rows is None:
        ok = False
        print(f"FAIL scout after {took:.0f}s: {' | '.join(n['message'] for n in drain_anomalies())}")
    else:
        print(f"PASS scout: {len(rows)} rows in {took:.0f}s")
        for r in rows[:8]:
            when = r["published_at"].date().isoformat() if r["published_at"] else "undated"
            print(f"  - [{when}] {r['title'][:90]}\n    {r['url']}")

    t0 = time.monotonic()
    try:
        texts = await prov._score_groups_openrouter([ITEMS])
        results = prov._parse_score_group(ITEMS, texts[0])
    except Exception as exc:  # the no-Claude guard, or anything else
        ok = False
        print(f"\nFAIL scoring: {exc}")
    else:
        took = time.monotonic() - t0
        # Count the ids the REPLY carried — _parse_score_group returns one
        # result per item whatever the reply held (an omission scores 0).
        answered = {str(r.get("item_id")) for r in P._score_rows(texts[0])
                    if isinstance(r, dict)} & {it.item_id for it in ITEMS}
        verdict = "PASS" if len(answered) == len(ITEMS) else "FAIL"
        ok = ok and verdict == "PASS"
        print(f"\n{verdict} scoring: {len(answered)}/{len(ITEMS)} scored in {took:.0f}s")
        for r in results:
            print(f"  - {r.item_id} {r.relevance_score:3d}  {r.relevance_reason[:100]}")

    print("\nserved by:", ", ".join(sorted(set(served))) or "—")
    total = 0.0
    for u in prov.drain_usage():
        total += u["cost_usd"]
        print(f"  {u['model']}: in {u['input_tokens']} / cached {u['cache_read_tokens']}"
              f" / out {u['output_tokens']} tok, {u['web_search_requests']} searches,"
              f" {u['web_fetch_requests']} fetches → ${u['cost_usd']:.4f}")
    # The ledger RECORDS OpenRouter's usage.cost (pricing.charged_upstream), so
    # "ledger" vs "charged" only confirms it stored the field (they differ only
    # if a call failed — the ledger keeps a refused reply's cost too). The table
    # estimate is the one that tracks the wire: it prices search QUERIES as
    # billed calls, and a large gap is that ratio (30 queries ~ 7 calls on
    # 2026-09-23) — the reason the table must never price these rows.
    print(f"ledger total ${total:.4f} · OpenRouter charged ${sum(charged):.4f}"
          f" · table estimate ${sum(estimated):.4f}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
