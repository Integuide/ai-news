"""Anthropic API price table + cost computation for recorded usage.

Rates are USD per million tokens, from platform.claude.com/docs pricing
(fetched 2026-07-29; the Fable 5.1 row added 2026-09-04, the whole table
re-verified 2026-09-11, the Opus 5.5 row added 2026-09-23, the Fable 5.2 row
2026-11-10, the Sonnet 5.5 row's cache reads corrected 2026-11-13, the Opus 5.6
and Sonnet 5.6 rows added 2026-12-22 — re-verify a row against the date beside
it, not the header date). Costs are computed at *read/record* time from raw token
counts, so a price correction here re-prices history only if you recompute;
we deliberately store the computed cost on each usage row (what we believed
the call cost when it ran) AND keep the raw counts so a corrected table can
re-derive totals (``scripts/reprice_llm_usage.py`` does exactly that — it was
written for the Sonnet 5 correction below and is the tool for the next one).

Multipliers that stack (all applied here):
- Message Batches API: 50% off every token category.
- Prompt cache: reads 0.1x base input — 0.025x on Fable 5.1 / 5.2, 0.05x on
  Opus 5.5 / 5.6 and Sonnet 5.5 / 5.6, per model, see
  ``ModelRates.cache_read_mult``; writes 1.25x (5-minute TTL) or
  2x (1-hour TTL) base input. We only ever request the 5m TTL, and the
  usage snapshot doesn't distinguish, so writes are priced at the 5m rate.
- Web search server tool: $10 per 1,000 searches, billed on top of tokens
  (errors aren't billed; the API only counts executed searches).
  Web fetch has no per-use fee (tokens only).

Considered and deliberately NOT modeled: code-execution container time. The
20260209 web_search/web_fetch revisions run their dynamic filtering via
server-side code execution, but code execution is free when used with those
tools (it's only billed for standalone use, which the pipeline never does).

Known under-count: a call that is billed but whose response never reaches us
(an abandoned/timed-out batch, a dropped long non-streaming response) can't be
recorded — the batch path logs a WARNING with the batch id when that happens.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class ModelRates:
    """USD per MTok for one model family."""

    input: float
    output: float
    # Cache-read multiplier on base input. 0.1x everywhere except Fable 5.1
    # (0.025x, $0.25/MTok — a quarter of Fable 5's rate), Fable 5.2 (0.025x
    # of its lower base, $0.20/MTok), Opus 5.5 / 5.6 (0.05x, $0.20/MTok) and
    # Sonnet 5.5 / 5.6 (0.05x, $0.10/MTok). Not a rounding detail here: cache reads dominate
    # this pipeline's editorial spend, so pricing 5.1 reads at 0.1x would
    # overstate the biggest line in the ledger four-fold.
    cache_read_mult: float = 0.1
    # A second rate card for long prompts: when one call's prompt (input +
    # cache reads + cache writes) is over ``long_context_threshold`` tokens,
    # ``long_context`` prices the WHOLE call (Haiku 5.5: $0.10/$0.50 up to
    # 100K, $0.50/$2.50 above). None = one rate at any length.
    long_context_threshold: int | None = None
    long_context: "ModelRates | None" = None

    @property
    def cache_read(self) -> float:
        return self.input * self.cache_read_mult

    @property
    def cache_write_5m(self) -> float:
        return self.input * 1.25

    def for_prompt(self, prompt_tokens: int) -> "ModelRates":
        """The rate card for a call whose prompt is ``prompt_tokens`` long.

        A server-tool loop reports its iterations' usage summed, so its total
        can cross the threshold when no single iteration did — the long card
        then OVER-prices it, the safe direction for this table."""
        if (self.long_context is not None and self.long_context_threshold is not None
                and prompt_tokens > self.long_context_threshold):
            return self.long_context
        return self


# Longest-prefix match against the model id the API reported (which may carry
# a date suffix, e.g. "claude-haiku-4-5-20251001"). Order doesn't matter —
# the lookup picks the longest matching prefix.
_RATES: dict[str, ModelRates] = {
    "claude-fable-5": ModelRates(10.0, 50.0),
    # Fable 5.1: same input/output/write rates as Fable 5, cache reads at
    # 0.025x ($0.25/MTok). Longest-prefix lookup puts it ahead of the
    # "claude-fable-5" key.
    "claude-fable-5-1": ModelRates(10.0, 50.0, cache_read_mult=0.025),
    # Fable 5.2 (pricing table read 2026-11-10): "$8 / MTok | $10 / MTok |
    # $16 / MTok | $0.20 / MTok | $40 / MTok" (base input, 5m writes, 1h
    # writes, cache reads, output). Without this row it prefix-matches
    # "claude-fable-5" and over-prices input/output/writes by 25% and cache
    # reads five-fold. The 5.1 and 5 rows stay: stored rows re-price
    # against them (scripts/reprice_llm_usage.py).
    "claude-fable-5-2": ModelRates(8.0, 40.0, cache_read_mult=0.025),
    "claude-mythos-5": ModelRates(10.0, 50.0),
    "claude-opus-5": ModelRates(5.0, 25.0),
    # Opus 5.5 (pricing page read 2026-09-23): "$4 / MTok | $5 / MTok |
    # $8 / MTok | $0.20 / MTok | $20 / MTok", footnote "Cache hits and
    # refreshes on Claude Opus 5.5 are priced at 0.05x the base input
    # price". Without this row it prefix-matches "claude-opus-5" and
    # over-prices input/output/writes by 25% and cache reads by 150%.
    "claude-opus-5-5": ModelRates(4.0, 20.0, cache_read_mult=0.05),
    # Opus 5.6 (model page read 2026-12-22): Opus 5.5's price in every
    # column: $4 input, $5 5m writes, $8 1h writes, $0.20 cache reads, $20
    # output. Its own row for the same reason: the prefix it would fall
    # through to is Opus 5's.
    "claude-opus-5-6": ModelRates(4.0, 20.0, cache_read_mult=0.05),
    "claude-opus-4": ModelRates(5.0, 25.0),  # 4.5-4.8 tier
    "claude-opus-4-1": ModelRates(15.0, 75.0),
    "claude-opus-4-0": ModelRates(15.0, 75.0),
    # Legacy Opus 4.0's DATED full id (claude-opus-4-20250514) would otherwise
    # prefix-match the $5 "claude-opus-4" tier — an underestimate, the one
    # direction the fallback design forbids. (Opus 4.5+ date suffixes start
    # "claude-opus-4-5…", so they never hit this key.)
    "claude-opus-4-2025": ModelRates(15.0, 75.0),
    # Sonnet 5's $2/$10 launched as introductory pricing "through 2026-08-31",
    # and this table scheduled the announced $3/$15 for Sep 1. Anthropic then
    # made $2/$10 the standard price and cancelled the increase (pricing page,
    # read 2026-09-11) — so every Sonnet 5 row recorded 2026-09-01..11 was
    # OVER-stated by 50% on its token cost (the 2026-09-11 /check-costs found
    # the ledger ~15-18% above the true week). Flat rate now, no date branch;
    # the stored rows are re-derived by scripts/reprice_llm_usage.py.
    "claude-sonnet-5": ModelRates(2.0, 10.0),
    # Sonnet 5.5 (2026-09-29): Sonnet 5's price EXCEPT cache reads, which are
    # half (pricing table read 2026-11-13: "$2 / MTok | $2.50 / MTok |
    # $4 / MTok | $0.10 / MTok | $10 / MTok", footnote "Cache hits and
    # refreshes on Claude Opus 5.5 and Claude Sonnet 5.5 are priced at 0.05x
    # the base input price"). This row carried the 0.1x default from
    # 2026-09-29 to 2026-11-13, so every Sonnet 5.5 row recorded in between
    # has its cache reads priced double (found by the 2026-11-13
    # /check-costs; scripts/reprice_llm_usage.py re-derives them).
    "claude-sonnet-5-5": ModelRates(2.0, 10.0, cache_read_mult=0.05),
    # Sonnet 5.6 (model page read 2026-12-22): Sonnet 5.5's price in every
    # column: $2 input, $2.50 5m writes, $4 1h writes, $0.10 cache reads,
    # $10 output. Without the row its cache reads price double, at Sonnet 5's.
    "claude-sonnet-5-6": ModelRates(2.0, 10.0, cache_read_mult=0.05),
    "claude-sonnet-4": ModelRates(3.0, 15.0),
    "claude-haiku-4-5": ModelRates(1.0, 5.0),
    # Haiku 5.5 (2026-10-07, claude-api skill pricing table): $0.10/$0.50
    # when the prompt is 100K tokens or fewer, $0.50/$2.50 above; cache reads
    # 0.1x and 5-minute writes 1.25x of whichever input rate applies.
    "claude-haiku-5-5": ModelRates(
        0.10, 0.50, long_context_threshold=100_000,
        long_context=ModelRates(0.50, 2.50)),
    # Legacy Haiku's real ids are number-first ("claude-3-5-haiku-…") — the
    # family-first naming only started at 4.5.
    "claude-3-5-haiku": ModelRates(0.8, 4.0),
    # OpenAI GPT-6 via OpenRouter (the scouts + scoring since 2026-09-23;
    # openrouter.ai/api/v1/models and developers.openai.com/api/docs/pricing,
    # read 2026-09-23 — permanent prices, no promo). Cached input is 0.1x and
    # cache writes 1.25x, the table's defaults. Native web search is $10/1k,
    # the same WEB_SEARCH_COST_PER_REQUEST; OpenRouter's own fetch engine is
    # free. Prompts over 272K tokens bill 2x input / 1.5x output — ours are
    # far below it, so it is not modelled.
    "openai/gpt-6-luna": ModelRates(0.10, 0.50),
    "openai/gpt-6-sol": ModelRates(2.0, 10.0),
    # Google, through OpenRouter (the podcast's listening check;
    # openrouter.ai/api/v1/models, read 2026-12-23). Audio in is the text rate.
    "google/gemini-helium": ModelRates(1.50, 7.50, cache_read_mult=0.05),
}

WEB_SEARCH_COST_PER_REQUEST = 10.0 / 1000  # $10 per 1,000 searches
BATCH_DISCOUNT = 0.5

# Unknown model fallback: price as the most expensive tier so a new model id
# shows up as a (conservative) overestimate rather than silently free.
_FALLBACK = ModelRates(10.0, 50.0)


def charged_upstream(model: str) -> bool:
    """An OpenRouter row ("vendor/slug" — a Claude id never has a slash): its
    stored cost is the charge OpenRouter REPORTED (``usage.cost``), not this
    table's estimate, because its search count is not its search bill —
    OpenRouter reports search QUERIES while OpenAI bills search CALLS, several
    queries each (a live scout reported 30 and was billed ~7; the table said
    $0.32, OpenRouter charged $0.094 — 2026-09-23). The rows above price an
    OpenRouter reply only when it carries no cost; re-pricing leaves these
    rows alone (``scripts/reprice_llm_usage.py``) — ALL of them, the rare
    table-priced ones included (no column tells them apart), so a table
    correction never reaches an OpenRouter row."""
    return "/" in (model or "")


def rates_for(model: str, on: date | None = None) -> ModelRates:
    """Longest-prefix rate lookup.

    ``on`` is the date the call ran. It is UNUSED today: no row in the table
    is date-dependent — the one that was, Sonnet 5's scheduled 2026-09-01
    increase, never happened. The parameter stays because the ledger passes
    the editorial date on every record and the re-derivation script passes
    each row's ``run_date``, so re-adding a dated tier stays local to this
    module. ``_RATES`` has no date dimension, so that means re-adding the
    date branch HERE, not just a table row — a row alone is silently
    date-blind. (The lesson from the first shape of this function: ``None``
    must never mean "the old rate".)"""
    del on  # no dated tier at present; see the docstring
    best_key = ""
    for key in _RATES:
        if model.startswith(key) and len(key) > len(best_key):
            best_key = key
    return _RATES[best_key] if best_key else _FALLBACK


def compute_cost_usd(
    model: str,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    web_search_requests: int = 0,
    web_fetch_requests: int = 0,  # free — observability only
    batch: bool = False,
    on: date | None = None,
) -> float:
    """USD cost of one API call's usage snapshot."""
    r = rates_for(model, on=on).for_prompt(
        input_tokens + cache_read_tokens + cache_write_tokens)
    per_mtok = (
        input_tokens * r.input
        + output_tokens * r.output
        + cache_read_tokens * r.cache_read
        + cache_write_tokens * r.cache_write_5m
    )
    cost = per_mtok / 1_000_000
    if batch:
        cost *= BATCH_DISCOUNT
    # The search fee is a flat per-request charge; the batch discount applies
    # to tokens only.
    cost += web_search_requests * WEB_SEARCH_COST_PER_REQUEST
    return cost
