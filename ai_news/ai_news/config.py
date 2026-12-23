"""Central configuration for ai_news.

Mirrors the sibling subprojects (by-your-hand / qa-bot): ``load_dotenv()`` at
import, then plain ``os.getenv()`` constants. No pydantic BaseSettings.

Dev port: ``8<P>N0``, where P is this product's prefix (**83**) and N is
the number in a branch name ending ``_claude_<N>`` (``…_claude_2`` → 8320).
Other branches default to 8301.
"""

import logging
import os
import re
import subprocess
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class ConfigError(RuntimeError):
    """Raised at runtime startup when a required service isn't configured.

    Keeps the app/pipeline from silently degrading to the SQLite/stub fallbacks,
    which now exist only for the test suite (and the assembly safety-net).
    """


# --- Runtime environment ----------------------------------------------------

ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
IS_PRODUCTION = ENVIRONMENT == "production"


def _env_bool(name: str, default: bool) -> bool:
    """Parse a boolean env var (1/true/yes/on → True). Unset → ``default``."""
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


# --- Editorial calendar -----------------------------------------------------

# The timezone the *edition calendar* runs on. ``run_date`` — the calendar date
# stamped on an Issue (and used by the Manifold snapshot/swing per-day dedup,
# the X ingest-stat day buckets, and the "Today's date:" grounding line in the
# prompts) — is "today" in THIS zone, not UTC. The daily edition is scheduled
# around Sydney mornings (preview 06:30 Sydney = 20:30 UTC the *previous* day),
# so a UTC date stamps every scheduled edition with yesterday's date and makes
# a daytime-Sydney manual run collide with a scheduled edition under the
# same-run_date guards. Timestamps that are genuine instants (fetched_at,
# sent_at, created_at, cursors, the review window) stay UTC.
_DEFAULT_EDITORIAL_TIMEZONE = "Australia/Sydney"


def _editorial_tz_from_env() -> ZoneInfo:
    """Resolve ``EDITORIAL_TIMEZONE`` from the env, defaulting to Sydney.

    A typo'd zone name must not crash config import (the same normalise-don't-
    crash stance as the ISSUE_* envelope below): log it loudly and keep
    publishing on the default calendar.
    """
    name = (os.getenv("EDITORIAL_TIMEZONE") or _DEFAULT_EDITORIAL_TIMEZONE).strip()
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        logger.error(
            "Invalid EDITORIAL_TIMEZONE %r — falling back to %s",
            name, _DEFAULT_EDITORIAL_TIMEZONE,
        )
        return ZoneInfo(_DEFAULT_EDITORIAL_TIMEZONE)


EDITORIAL_TZ = _editorial_tz_from_env()
# The resolved zone actually in use (reflects the fallback on a bad env value).
EDITORIAL_TIMEZONE = EDITORIAL_TZ.key


def editorial_today(now: datetime | None = None) -> date:
    """Today's *edition* date — the current calendar date in ``EDITORIAL_TZ``.

    Every "what edition day is it" computation routes through here (Issue
    run_date, the Manifold per-day dedup, X ingest-stat buckets, the prompts'
    grounding date). Pass ``now`` to derive the edition date for a known
    instant (tests, replayed runs); a naive value is treated as UTC (a SQLite
    round-trip hands back naive datetimes).
    """
    if now is None:
        return datetime.now(EDITORIAL_TZ).date()
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(EDITORIAL_TZ).date()


# --- Networking / ports -----------------------------------------------------

PORT_BASE = 8300  # ai_news product prefix (qa-bot=8100, by-your-hand=8200)


def _get_port_from_branch() -> int:
    """Derive the dev port from the current git branch (``*_claude_N`` → 83N0)."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            branch = result.stdout.strip()
            match = re.search(r"_claude_(\d+)$", branch)
            if match:
                return PORT_BASE + (int(match.group(1)) * 10)
    except Exception:  # pragma: no cover - git not available
        pass
    return PORT_BASE + 1  # default for master / other branches


_api_port_env = os.getenv("API_PORT")
API_PORT = int(_api_port_env) if _api_port_env else _get_port_from_branch()
API_HOST = os.getenv("API_HOST", "0.0.0.0")


def _parse_forwarded_allow_ips(raw: str | None) -> list[str]:
    """The reverse-proxy peers whose forwarded-client headers we trust.

    uvicorn's ``forwarded_allow_ips`` contract: a comma-separated list of IPs
    or CIDR networks, or a literal ``*`` for every peer. Empty/unset → loopback
    only (nginx on the same box). Shared by ``server/main.py`` (uvicorn's
    X-Forwarded-For rewrite) and ``server/routes._client_ip`` (X-Real-IP), so
    the two can't disagree about who is a proxy.
    """
    parts = [p.strip() for p in (raw or "").split(",") if p.strip()]
    return parts or ["127.0.0.1"]


FORWARDED_ALLOW_IPS: list[str] = _parse_forwarded_allow_ips(os.getenv("FORWARDED_ALLOW_IPS"))

# Public base URL — used to build unsubscribe / verify links. Defaults to the
# local dev server. In production set this to https://news.integuide.com.
APP_BASE_URL = os.getenv("APP_BASE_URL", f"http://localhost:{API_PORT}").rstrip("/")

# --- Database ---------------------------------------------------------------

# Postgres everywhere at runtime (postgresql://...). There is no silent SQLite
# fallback: the app + pipeline require DATABASE_URL to be set and fail fast if it
# isn't (see require_database / ai_news.db.init_db). SQLite is used only by the
# test suite, which passes a sqlite:// URL explicitly. May be None until the env
# is configured.
DATABASE_URL = os.getenv("DATABASE_URL")

# Postgres schema that owns all ai_news tables. Kept isolated from the shared
# package's ``shared`` schema. On SQLite this is translated away (see db.py).
DB_SCHEMA = "ai_news"

# --- LLM --------------------------------------------------------------------

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# Pinned to canonical IDs.
# Haiku 5.5 (2026-10-07): no stage defaults to it, but it is a supported
# AI_*_MODEL override — the provider gates (128K output, effort, the 20260209
# web tools) and the pricing row cover it. $0.10/$0.50 up to a 100K-token
# prompt, 5x above (see llm/pricing.py); thinks by default, effort default
# medium, refusals with no server-side fallback.
MODEL_HAIKU = "claude-haiku-5-5"
# Sonnet 5.6 (2026-12-22): Sonnet 5.5's successor at its price in every
# column ($2/$10, cache reads $0.10: llm/pricing.py), for the search/scoring
# tier, the funding and picture reads and the Luna fallback. Its breaking
# changes are no-ops here, as for Fable 5.2 below: we never send a
# ``thinking`` field, force tool_choice (only ``none``), or send a schema, and
# the ``claude-sonnet-5`` prefix gates (128K output, effort, the 20260209 web
# tools) cover it. What did change: its API default effort is ``medium``
# where 5.5's was ``high``, so the tier states its own (SEARCH_TIER_EFFORT);
# the prefix check Fable 5.2 brought applies to it too; and its classifiers
# decline more (bio, cryptanalysis), each a failover to
# ASSEMBLY_FALLBACK_MODEL.
MODEL_SONNET = "claude-sonnet-5-6"
MODEL_OPUS = "claude-opus-4-8"
# Fable 5.2 (2026-11-10): Fable 5.1's successor at a lower price ($8/$40
# against $10/$50, cache reads $0.20 against $0.25 — llm/pricing.py).
# Same request surface as 5.1 for this pipeline — thinking always on, forced
# tool_choice 400s (we only send ``none``), thinking blocks replayed verbatim
# (a failover model can't read them; the API drops them, unbilled) — with one
# change that bites: the preserved-thinking prefix check is enforced on EVERY
# account (on 5.1 and Opus 5.5 only on accounts created from 2026-08-31, so
# this account never met it). A request that replays a 5.2 thinking block
# after ``system``, ``tools`` or an earlier message changed is a 400 ("bound
# to a different conversation"). ``_run_tool_loop`` keeps ``system`` + ``tools``
# frozen per call and only appends; keep it that way (a paused turn's earlier
# segments are part of the history too — ``_create_checked`` stitches them in).
MODEL_FABLE = "claude-fable-5-2"
# Opus 5.6 (2026-12-22): the editorial tier and the podcast's script (its own
# knob, AUDIO_SCRIPT_MODEL). Opus 5.5's successor at its price
# ($4/$20, cache reads $0.20: half Fable 5.2's on input, output and writes,
# equal on reads). Its API default effort is ``medium`` (Fable's is ``high``);
# every editorial call states its own, so the move did not change the depth.
# The prefix check binds it as it does Fable 5.2 above. Its classifiers decline
# more than Opus 5.5's on LLM-pretraining research, biology and cryptography,
# all of which we report on: a declined call goes to ASSEMBLY_FALLBACK_MODEL.
MODEL_OPUS_5_6 = "claude-opus-5-6"
# The editorial tier — assembly, revise, the check-in writer, Claude's Vibes.
# Opus 5.6 since 2026-12-22, Fable 5.2 from 2026-11-10 until then (the per-stage
# $/month arithmetic, and what to judge the move by, are in
# docs/editorial.md, "LLM models and Fable handling"). A refusal or an outage
# fails over to ASSEMBLY_FALLBACK_MODEL (Opus 4.8). Roll back with
# AI_ASSEMBLY_MODEL=claude-fable-5-2 (revise and corrections follow assembly),
# and AI_CHECKIN_MODEL / AI_VIBES_MODEL likewise.
MODEL_EDITORIAL = MODEL_OPUS_5_6


# One switch for a cheap run off production: when set, every Claude stage
# defaults to this model (e.g. claude-haiku-5-5) — scoring, the search tier,
# assembly/revise, check-ins, Vibes, the memo, the author-notes reader — while
# a stage's own AI_*_MODEL still wins and Luna still takes the scouts and
# scoring wherever its key is set. Unset (the default, and always in
# production) = the per-stage mix below.
DEFAULT_MODEL_OVERRIDE = os.getenv("AI_DEFAULT_MODEL", "").strip()


def _default_model_for_stage(stage: str = "scoring") -> str:
    """Per-stage default model — the same in every environment.

    The **bulk / search** stages (scoring all ingested items, the web-search
    scouts) run on **Sonnet 5.6** — near-Opus quality on these
    structured-judgement tasks at 0.4x the Opus token price (the launch
    "intro" $2/$10 became the standard price; the $3/$15 announced for
    2026-09-01 was cancelled — see llm/pricing.py), which is what matters on
    the token-heavy scout stage — while the **editorial** calls (assembly,
    revise, the check-in writer, Vibes) run on ``MODEL_EDITORIAL`` (Opus 5.6
    since 2026-12-22; Fable 5.2 before, Opus 5.5 before 2026-11-10): a few
    judgement-heavy calls a day where quality matters more than the token
    price. Opus 4.8 stays as the
    refusal/outage fallback only (``ASSEMBLY_FALLBACK_MODEL``). The scouts and
    scoring run on Luna over this wherever ``OPENROUTER_API_KEY`` is set
    (below). ``AI_SCORING_MODEL`` / ``AI_ASSEMBLY_MODEL`` / ``AI_SEARCH_MODEL``
    override per stage.

    Dev / staging / test ran Haiku everywhere until 2026-10-08; since then
    they run the production mix (maintainer's call), so a dry run shows what
    production would do. That is affordable because nothing runs it on a
    schedule: the staging droplet's pipeline timers are disabled and dev runs
    are manual. What one costs is in docs/editorial.md ("LLM models and Fable
    handling"); most of it is the editorial calls. ``AI_DEFAULT_MODEL`` (above)
    puts every stage on one cheaper model to iterate cheaply. The suite never
    reaches a model (StubProvider, and conftest nulls both API keys).
    """
    if DEFAULT_MODEL_OVERRIDE:
        return DEFAULT_MODEL_OVERRIDE
    return MODEL_EDITORIAL if stage == "assembly" else MODEL_SONNET


SCORING_MODEL = os.getenv("AI_SCORING_MODEL", _default_model_for_stage("scoring"))
ASSEMBLY_MODEL = os.getenv("AI_ASSEMBLY_MODEL", _default_model_for_stage("assembly"))
# The web-search scouts + Manifold swing investigations (search-tool calls that
# read lots of third-party text but make simpler judgements than assembly).
SEARCH_MODEL = os.getenv("AI_SEARCH_MODEL", _default_model_for_stage("search"))
# Where a refused synchronous LLM call retries — the editorial model's safety
# classifiers can refuse a benign batch of AI-safety news (we report ON cyber/bio-risk
# research daily), and Opus 4.8 predates those classifiers. It is one of the
# fallback targets Anthropic permits for Opus 5.6 (Opus 5 and 5.5 are the others).
# Also unlike Opus 5.6 and Fable, Opus 4.8 never needs the 30-day data-retention org
# setting. Named
# for the editorial calls (the only stages on a refusal-capable model by
# default), but it backs EVERY sync call routed
# through provider._create_checked — scoring's sync fallback and the scouts
# included, should those stages ever point at a Mythos-class model.
ASSEMBLY_FALLBACK_MODEL = os.getenv("AI_ASSEMBLY_FALLBACK_MODEL", MODEL_OPUS)

# --- GPT-6 Luna via OpenRouter (the scouts + scoring, since 2026-09-23) -------
# The two bulk stages — the web-search scouts and relevance scoring, ~93% of the
# Sonnet-tier spend — run on OpenAI's GPT-6 Luna through OpenRouter
# (ai_news/llm/openrouter.py): $0.10/$0.50 per MTok (cached $0.01, cache write
# $0.125) = 1/20 of Sonnet 5 in every token category, about level with it on
# the Artificial Analysis Intelligence Index at matched effort (Luna 37 max /
# 32 high; Sonnet 5 38 / 32). The saving is spent on READING MORE: more searches
# and page fetches per scout, fetches + fuller summaries per scoring group, and
# a deeper reasoning effort than Sonnet ran at. The maintainer's call: switch outright,
# judge the digest after a week (2026-09-23).
#
# Live only when BOTH a model id and OPENROUTER_API_KEY are set; otherwise the
# stages run on their Claude models exactly as before (SEARCH_MODEL /
# SCORING_MODEL, which stay Sonnet and are also the per-call fallback: any
# OpenRouter failure or refusal re-runs that one scout / scoring group on
# Claude, with an anomaly note). Empty model id = off. Rollback: unset
# OPENROUTER_API_KEY, or AI_SCOUT_OPENROUTER_MODEL= / AI_SCORING_OPENROUTER_MODEL=.
# The other search-tier stages (tips, roundups, research, Manifold, the memo,
# author-note discovery + approval) stay on Sonnet: ~$7/wk together, and the
# approval reader gates outbound email.
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_LUNA = "openai/gpt-6-luna"

# Luna in every environment, like the Claude defaults above — it only goes
# live where OPENROUTER_API_KEY is set (``openrouter_live``); without the key
# the stage runs its Claude model.
SCOUT_OPENROUTER_MODEL = os.getenv("AI_SCOUT_OPENROUTER_MODEL", MODEL_LUNA).strip()
SCORING_OPENROUTER_MODEL = os.getenv("AI_SCORING_OPENROUTER_MODEL", MODEL_LUNA).strip()


def openrouter_live(model_id: str) -> str:
    """The OpenRouter model a stage actually runs on — ``model_id`` when it is
    set AND the key is — else "" (the stage's Claude model). The one rule the
    provider and the ops panel share."""
    return model_id if (model_id and OPENROUTER_API_KEY) else ""
# Reasoning effort for both (Luna: none/low/medium/high/xhigh/max, default
# medium). "xhigh" sits between the AA figures for high (32 — where Sonnet 5
# ran by default) and max (37); the cost is output tokens at $0.50/MTok.
OPENROUTER_EFFORT = os.getenv("AI_OPENROUTER_EFFORT", "xhigh").strip()
# Concurrent scoring groups (OpenRouter has no request cap on paid models; the
# Sonnet sync path ran groups one at a time, which Luna's ~47 groups can't).
OPENROUTER_CONCURRENCY = max(1, int(os.getenv("AI_OPENROUTER_CONCURRENCY", "8")))
# Per-call timeouts, never retried (a hung call must reach the Claude fallback
# in minutes, not 3 x the timeout): a full-budget scout (30 tool steps at xhigh)
# gets ten minutes, a scoring group of 12 five.
OPENROUTER_TIMEOUT_S = max(30, int(os.getenv("AI_OPENROUTER_TIMEOUT", "600")))
SCORING_OPENROUTER_TIMEOUT_S = max(30, int(os.getenv("AI_SCORING_OPENROUTER_TIMEOUT", "300")))
# Run-scoped circuit breaker: after this many OpenRouter failures in a row (or
# at once on a 401/402/non-refusal 403 — a bad key or no credits repeats on
# every call) the provider stops trying Luna for OPENROUTER_BREAKER_COOLDOWN_S
# and the stages run on Claude, with ONE anomaly instead of one per call.
OPENROUTER_BREAKER_FAILURES = max(1, int(os.getenv("AI_OPENROUTER_BREAKER_FAILURES", "3")))
OPENROUTER_BREAKER_COOLDOWN_S = max(60, int(os.getenv(
    "AI_OPENROUTER_BREAKER_COOLDOWN", "1800")))
# Scout depth. max_tool_calls is OpenRouter's per-request server-tool step
# budget (searches AND fetches; 30 is its maximum) — against Sonnet's 16-24
# searches per row. Native OpenAI search ignores per-search caps, so this is
# the one breadth knob. Fetches read the pages behind the results (dates,
# authors, what a piece actually says); results kept per row go 15 → 30.
SCOUT_OPENROUTER_MAX_TOOL_CALLS = max(1, min(30, int(os.getenv(
    "AI_SCOUT_OPENROUTER_MAX_TOOL_CALLS", "30"))))
SCOUT_OPENROUTER_FETCH_MAX_USES = max(0, int(os.getenv(
    "AI_SCOUT_OPENROUTER_FETCH_MAX_USES", "12")))
SCOUT_OPENROUTER_MAX_RESULTS = max(1, int(os.getenv(
    "AI_SCOUT_OPENROUTER_MAX_RESULTS", "30")))
# Scoring depth: each group of 12 may fetch the pages of its thinnest items
# (0 = off), and the scorer sees each stored summary up to this many chars
# (the Claude path shows 600; adapters store up to 1200 — RSS, LW).
SCORING_OPENROUTER_FETCH_MAX_USES = max(0, int(os.getenv(
    "AI_SCORING_OPENROUTER_FETCH_MAX_USES", "4")))
SCORING_OPENROUTER_SUMMARY_CHARS = max(200, int(os.getenv(
    "AI_SCORING_OPENROUTER_SUMMARY_CHARS", "1200")))

# --- Batch API (50% cheaper, asynchronous) ----------------------------------
# Both the high-volume scoring stage and the single assembly / revise calls can
# run through the Message Batches API for a 50% token discount. It's asynchronous
# (submit → poll → results), so it's enabled by default only in production (the
# daily cron can afford to wait); dev / test stay synchronous for fast feedback.
# Each stage has its own flag so a quick manual run can keep assembly synchronous
# (fast feedback on the final editorial output) while scoring still batches.
SCORING_USE_BATCH = _env_bool("AI_SCORING_USE_BATCH", IS_PRODUCTION)
ASSEMBLY_USE_BATCH = _env_bool("AI_ASSEMBLY_USE_BATCH", IS_PRODUCTION)
# ...but a batch needs real volume behind it to be worth its latency. The
# discount scales with the tokens in the batch; the queue's tail latency does
# NOT — it is a fixed risk per submission, and the run blocks on it until
# BATCH_MAX_WAIT_S. At ONE request there is no aggregation benefit left at
# all: you buy a discount on a single call and pay the whole queue tail for
# it. The pipeline makes exactly such calls off the main scoring pass — the
# tips step scores a morning's tipped links, itemops scores one editor-added
# item — and they went through the queue too. On 2026-09-04 a one-request
# tips batch sat in_progress for 45 minutes (the same batches took 3-5 min on
# each of the four preceding mornings), holding the whole morning's digest
# behind it until the timeout fell back to sync; the preview email that
# normally lands ~07:15 Sydney was still unsent at 08:20.
# So: batch only from this many groups up, synchronous below it. Counted in
# GROUPS, not items — one group is _SCORING_BATCH (12) items (1-12 items = 1
# group, 13-24 = 2, 25-36 = 3), so the default of 2 means a pass needs 13+
# items before it goes near the queue. That is deliberately just past the
# degenerate case: the callers that genuinely must never queue now say so
# outright with use_batch=False, so this only has to catch whatever lands
# here without asking.
#
# The main scoring pass is far above that and still batches, which is where
# the discount actually is: prod ingests ~400-515 items/day and submits ~26-43
# groups (measured 2026-08-29..09-03). Only the small off-pass scores fall
# below. Raising this further trades more discount for less tail exposure, but
# note _score_groups_sync runs its groups SERIALLY — it was written as a
# failure fallback and this threshold promotes it to a routine path — so a
# high value turns N concurrent batched requests into N sequential full-price
# calls. Callers that must never queue say so explicitly (use_batch=False)
# rather than relying on their volume staying under this line.
SCORING_BATCH_MIN_GROUPS = max(1, int(os.getenv("AI_SCORING_BATCH_MIN_GROUPS", "2")))
# A group the model REFUSES inside the batch (stop_reason="refusal" — a safety
# classifier, not an error) is re-scored synchronously, where _create_checked
# fails over to ASSEMBLY_FALLBACK_MODEL; leaving it NEW just re-queues the same
# content into tomorrow's batch on the same model (2026-09-09/10: one
# cyber-flagged post took its 11 group-mates out unscored two mornings
# running). Observed rate: ~one group a day. But the trigger is a classifier,
# and a classifier change refuses BROADLY — every one of the ~26-43 groups
# would then walk _score_groups_sync serially, up to two calls each with the
# second at Opus prices, on a morning the batch itself succeeded. So: re-score
# at most this many refused groups per pass; the rest keep the leave-NEW
# degrade and the run files an anomaly naming the count. 0 disables the
# re-score entirely (every refused group leaves NEW, as before 2026-09-11).
SCORING_BATCH_REFUSED_RESCORE_MAX = max(
    0, int(os.getenv("AI_SCORING_BATCH_REFUSED_RESCORE_MAX", "3"))
)

# --- Assembly editor's web check ---------------------------------------------
# Give the assembly call the web_search tool so the editor can (a) verify the
# top story and (b) add a clearly-major story the whole source list missed (a
# new item needs a real URL the model actually found — enforced in code, same
# invariant as revise). Tool-using calls can't sensibly batch (a server-side
# search loop may pause mid-turn), so when this is on the assembly call is
# always synchronous and ASSEMBLY_USE_BATCH is ignored. On in every
# environment since 2026-10-08, with the production model mix (it was
# production-only while dev ran Haiku 4.5, which had no fetch tool); the
# suite stays hermetic on the stub, and tests that care set it explicitly.
# AI_ASSEMBLY_WEB_SEARCH=0 turns it off.
ASSEMBLY_WEB_SEARCH = _env_bool("AI_ASSEMBLY_WEB_SEARCH", True)
# Search budget for that editorial pass (distinct billed searches per day).
# Generous on purpose (raised 4→12, 2026-08-11): the 20260209 search tool runs
# its dynamic result-filtering via code execution, which draws on the same
# max_uses budget — a tight cap starves the model of real searches and it
# reports "limit exceeded" on its first attempts. Searches are ~$10/1k, so the
# headroom costs cents even if fully spent.
ASSEMBLY_WEB_SEARCH_MAX_USES = max(1, int(os.getenv("AI_ASSEMBLY_WEB_SEARCH_MAX_USES", "12")))
# The editor may ALSO open a candidate's URL with the server-side web_fetch tool
# to read the full article before selecting it / writing its blurb — so a blurb is
# grounded in the story, not just the headline + short summary (the pipeline never
# pre-fetches article bodies; the editor pulls only the ones it judges worth
# reading). Rides the same AI_ASSEMBLY_WEB_SEARCH switch and is only attached on
# models that support the tool (Fable/Opus-4.6+/Sonnet 5/4.6/Haiku 5.5 — not
# Haiku 4.5).
# This is the per-run fetch budget; set it to 0 to keep the editor's search but
# disable fetch. Raised 5→50 (2026-08-05, maintainer): effectively "read any
# candidate you're deciding on" — fetches carry no per-request fee, and the
# per-fetch content cap below keeps a fetch-happy day inside the context window
# (worst case ≈ 50 × 6k tokens ≈ $2.40 of Fable 5.2 input at $8/MTok; a
# typical day's 10-20 selective fetches ≈ +$8-24/mo — both were half that
# on Opus 5.5).
ASSEMBLY_WEB_FETCH_MAX_USES = max(0, int(os.getenv("AI_ASSEMBLY_WEB_FETCH_MAX_USES", "50")))
# Per-fetch content ceiling (tokens) passed to the web_fetch tool. Articles
# rarely need more than a few thousand tokens to judge/blurb; unbounded pages
# (a 100-page PDF, an infinite-scroll index) would blow the editorial context
# now that the fetch budget is generous. 0 = no cap.
ASSEMBLY_WEB_FETCH_CONTENT_TOKENS = max(
    0, int(os.getenv("AI_ASSEMBLY_WEB_FETCH_CONTENT_TOKENS", "6000")))
# Cap on editor-added (not-from-the-pool) items per issue — a backstop, not a
# channel: the source list + scout remain the primary gatherers.
ASSEMBLY_MAX_NEW_ITEMS = max(0, int(os.getenv("AI_ASSEMBLY_MAX_NEW_ITEMS", "2")))

# --- Editor tools (assembly + revise) -----------------------------------------
# The two editorial calls (assembly, revise) get the client-side archive toolkit
# (ai_news/archive_tools.py: search_archive / get_edition / get_review_feedback)
# plus a delegate_research tool that spins up a search-tier (Sonnet) researcher
# for a specific question and reports back with sources. Both ride the
# synchronous tool-loop paths only — the batch path can't pause for client
# tools, so a batched (dev/manual) assembly simply runs without them.
EDITOR_ARCHIVE_TOOLS = _env_bool("AI_EDITOR_ARCHIVE_TOOLS", True)
# Ceiling on client-side tool round-trips per editorial call.
EDITOR_MAX_TOOL_TURNS = max(1, int(os.getenv("AI_EDITOR_MAX_TOOL_TURNS", "8")))
# How many Sonnet researchers one editorial call may spawn (0 = tool not offered).
EDITOR_RESEARCH_MAX_USES = max(0, int(os.getenv("AI_EDITOR_RESEARCH_MAX_USES", "3")))
# Web-search budget per spawned researcher (headroom for the 20260209 tool's
# code-exec filtering — see ASSEMBLY_WEB_SEARCH_MAX_USES). Raised 8→16
# 2026-08-21 alongside the scoped-scout seed budgets: their failures showed
# the filtering machinery ALONE can spend 9-16 invocations on a heavy day,
# i.e. 8 can be fully eaten before one real search runs — and unlike the
# scouts, this call has no all-errored retry or anomaly note (it doesn't go
# through search_web), so an eaten budget degrades silently to "couldn't
# find anything" prose in the researcher's report.
EDITOR_RESEARCH_WEB_SEARCH_MAX_USES = max(
    1, int(os.getenv("AI_EDITOR_RESEARCH_WEB_SEARCH_MAX_USES", "16"))
)
# Pictures one editorial call (an assembly, or one reply's revise) may look at
# itself through view_post_images (pipeline/media.py), on top of the readings
# every X post's pictures already carry. Each one rides every later request of
# the call (about 1,900 tokens on Fable 5.2, measured on 9 posts' pictures on
# 2026-12-18), so this is the spend bound: docs/ingestion.md#x-media has the
# $ a month. 0 = the tool is not offered. At most 20: past 20 images in one
# request the API takes none over 2000 px, and X's large photos are 2048.
EDITOR_PICTURES_MAX = min(20, max(0, int(os.getenv("AI_EDITOR_PICTURES_MAX", "6"))))

# --- Cross-day editorial memory ----------------------------------------------
# The assembly/revise editor learns from recent maintainer feedback two ways
# (see ai_news/editorial_memory.py):
#   1. a rolling memo of DURABLE standing preferences, distilled by the LLM from
#      the maintainer's review replies over the last N editorial days, fed to
#      BOTH assembly and revise;
#   2. the previous SENT edition (draft → reply → published) fed to assembly so
#      it can follow developing stories and see the effect of past feedback.
# Distillation is a judgement call, so it runs on the search/scoring tier
# (Sonnet 5.6) rather than the cheap
# default; override with AI_EDITORIAL_NOTES_MODEL.
EDITORIAL_NOTES_MODEL = os.getenv(
    "AI_EDITORIAL_NOTES_MODEL", _default_model_for_stage("search")
)
EDITORIAL_NOTES_WINDOW_DAYS = max(1, int(os.getenv("AI_EDITORIAL_NOTES_WINDOW_DAYS", "14")))
# The memo's hard length limit, in characters. It was a bare `[:2000]` on the
# distiller's reply, which the distiller was never told about: 22 of the 28
# memos from 2026-11-07 to 12-04 were cut mid-word at it (every one from
# 11-14), so the editor's last standing preference or two went missing each
# morning, and which ones was down to the order the distiller wrote them in.
# The whole bullets of those memos averaged 329 characters, so the eight the
# prompt allows need about 2,650. The prompt now states this limit and a word
# budget that lands clear of it, both filled from this knob at call time
# (`prompts.editorial_notes_system_prompt`: 3,000 and about 400 words at the
# default, 2,000 and about 260 at the old size), so setting the knob moves the
# distiller with the clip. A memo still over the limit loses whole bullets
# from the end, with a `memo` anomaly (`provider._clip_memo`). Retro
# 2026-12-04.
EDITORIAL_NOTES_MAX_CHARS = max(
    200, int(os.getenv("AI_EDITORIAL_NOTES_MAX_CHARS", "3000"))
)

# Reasoning effort for the editorial calls (assembly, revise, check-ins,
# Claude's Vibes, and a correction to a sent edition). Assembly and revise run
# at "xhigh" since 2026-12-05 (the maintainer's yes to the 12-04 retro's
# carried proposal; they ran at "high" from 2026-08-02, when "xhigh" was
# dropped to trim thinking-token spend, until then); check-ins, Vibes and
# corrections stay at "high". A correction has its own knob since that move,
# so it kept its depth: it read REVISE_EFFORT before, and its pass must end
# inside corrections.PASS_BUDGET_S (240 s). The cost case is in
# docs/editorial.md#effort. Roll back with AI_ASSEMBLY_EFFORT=high and
# AI_REVISE_EFFORT=high in the droplet's .env, no deploy. Pinned per call, not
# left to the model: the API defaults differ (Fable 5.2 "high", Opus 5.6
# "medium"), so a model swap or a rollback never changes the depth. The
# search/scoring tier states its own the same way (SEARCH_TIER_EFFORT, below).
# It is applied only on models that accept output_config.effort
# (Fable/Mythos, Opus 4.6+, Sonnet
# 5 / 4.6, Haiku 5.5) and silently omitted on Haiku 4.5 / older Sonnet, which 400
# on the parameter — see provider._effort_config. Empty string ("") disables
# it (use the model's default depth).
# "high" (check-ins, Vibes, corrections) was tuned on Fable 5.1 / Opus 5.5 and
# is unmeasured on Fable 5.2 and Opus 5.6 (levels are recalibrated per model);
# docs/editorial.md#effort has what "medium" could save and the cheapest test.
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")


def _effort_env(name: str, default: str = "high") -> str:
    """An effort knob's value: a known level, or "" (the model's default).

    Anything else falls back to ``default`` with a WARNING. An unknown level
    is a 400 on the call AND on its failover (which carries the same value),
    so a typo used to degrade assembly to the stub with nothing pointing at
    the knob (open since PR #401's review, 2026-07-02)."""
    raw = os.getenv(name, default).strip().lower()
    if raw and raw not in EFFORT_LEVELS:
        logger.warning(
            "Invalid %s %r — using %r (valid: %s, or empty for the model default)",
            name, raw, default, ", ".join(EFFORT_LEVELS),
        )
        return default
    return raw


ASSEMBLY_EFFORT = _effort_env("AI_ASSEMBLY_EFFORT", "xhigh")
REVISE_EFFORT = _effort_env("AI_REVISE_EFFORT", "xhigh")
CHECKIN_EFFORT = _effort_env("AI_CHECKIN_EFFORT")
VIBES_EFFORT = _effort_env("AI_VIBES_EFFORT")
CORRECTION_EFFORT = _effort_env("AI_CORRECTION_EFFORT")
# The search/scoring tier's Claude calls: tips, roundups, the editors'
# researcher, Manifold, the memo, author-contact discovery and the approval
# reader, plus scoring and the scouts when they run on Claude (the funding and
# picture reads have knobs of their own). They sent no level until 2026-12-22
# and so ran at Sonnet 5.5's API default, "high"; Sonnet 5.6's default is
# "medium". Stated here, so the depth is ours and not the model's: "medium",
# where a small test (3 searches a call; production allows 16) had Sonnet 5.6
# reaching the same findings as at "high" for about what 5.5 cost, and "high"
# costing about a third more (docs/editorial.md#effort).
SEARCH_TIER_EFFORT = _effort_env("AI_SEARCH_TIER_EFFORT", "medium")
# The correction call's read-only web tools (server-side search and fetch, a
# few of each), so the editor applying a "Correction:" can check what the
# request leaves open instead of only removing it. Small on purpose: the whole
# corrections pass must end inside corrections.PASS_BUDGET_S, and a call cut
# off there spends one of the request's two attempts. 0 turns that tool off.
CORRECTION_WEB_SEARCH_MAX_USES = max(0, int(os.getenv("AI_CORRECTION_WEB_SEARCH_MAX_USES", "3")))
CORRECTION_WEB_FETCH_MAX_USES = max(0, int(os.getenv("AI_CORRECTION_WEB_FETCH_MAX_USES", "3")))
# How often to poll a submitted batch, and the max wait before falling back to
# synchronous calls (batches usually finish in minutes; the SLA is 24h).
BATCH_POLL_INTERVAL_S = int(os.getenv("AI_BATCH_POLL_INTERVAL", "30"))
BATCH_MAX_WAIT_S = int(os.getenv("AI_BATCH_MAX_WAIT", "7200"))  # 2 hours

# --- Check-ins (the retrospective "N Days On" sections) ----------------------
# Each edition looks back at the editions from ~30 and ~183 days earlier and
# writes a short "what has happened since" note under the day's news (with a
# link to that edition on the public archive + up to a few follow-up links).
# Generated by a dedicated per-lookback call on the EDITORIAL tier (see
# CHECKIN_MODEL below: the call doubles as the hindsight grader, so it shares
# the editor's judgement) with web_search plus the
# client-side archive tools (ai_news/archive_tools.py) so it can consult
# interim editions without them all being stuffed into context. Best-effort: a
# failed check-in drops its section, never the digest.
CHECKIN_ENABLED = _env_bool("AI_CHECKIN_ENABLED", True)


def _parse_checkin_lookbacks(raw: str | None) -> list[tuple[int, str]]:
    """``"30:30 Days On,183:Six Months On"`` → ``[(30, "30 Days On"), …]``.

    Malformed entries are logged and skipped (normalise-don't-crash, like the
    editorial-timezone parsing); an entirely unusable value falls back to the
    default pair so a typo'd env can't silently kill the feature.
    """
    default = [(30, "30 Days On"), (183, "Six Months On")]
    raw = (raw or "").strip()
    if not raw:
        return default
    out: list[tuple[int, str]] = []
    seen_days: set[int] = set()
    for part in raw.split(","):
        days_s, _, label = part.partition(":")
        try:
            days = int(days_s.strip())
        except ValueError:
            days = 0
        label = label.strip()
        # Duplicate day counts are rejected too: two sections would share a
        # patch kind ("30d"), so a revise edit would apply to both.
        if days > 0 and label and days not in seen_days:
            seen_days.add(days)
            out.append((days, label))
        else:
            logger.warning("Invalid AI_CHECKIN_LOOKBACKS entry %r — skipping", part)
    if not out:
        logger.error("AI_CHECKIN_LOOKBACKS %r unusable — using the defaults", raw)
        return default
    return out


CHECKIN_LOOKBACKS = _parse_checkin_lookbacks(os.getenv("AI_CHECKIN_LOOKBACKS"))
# How far from the exact lookback date the target edition may be. Default 0 —
# exact day or nothing: the digest is daily, so every past edition gets its own
# check-in on its own anniversary anyway, and a tolerance window would let two
# consecutive editions check in on the SAME old edition across a publishing gap.
CHECKIN_TOLERANCE_DAYS = max(0, int(os.getenv("AI_CHECKIN_TOLERANCE_DAYS", "0")))
# The check-in writer's model — the editorial tier by default (Opus 5.6).
# Promoted from the search tier 2026-07-27: the call doubles as the hindsight
# grader ("did our picks matter?"), the judgement that feeds the weekly retro,
# so it should share the editor's standards. It is one tool loop a day, and a
# second — so about double the cost — once the archive is six months old and
# "Six Months On" starts (about 2026-12-14: the production template's
# 2026-06-14 archive floor + 183 days); the stage's cost figures are in
# docs/editorial.md, "LLM models and Fable handling". Back to Fable 5.2:
# AI_CHECKIN_MODEL=claude-fable-5-2. A
# refusal/outage on this call fails over to ASSEMBLY_FALLBACK_MODEL like every
# sync call through _create_checked, and a total failure only omits the section.
CHECKIN_MODEL = os.getenv("AI_CHECKIN_MODEL", _default_model_for_stage("assembly"))
# Web-search budget per check-in call (each edition runs one call per lookback).
# Sized for the per-story format: the writer covers EVERY story of the old
# edition (typically ISSUE_TARGET_ITEMS=3, sometimes more), budgeting searches
# toward the stories that plausibly moved.
# (Raised 6→12, 2026-08-11 — headroom for the 20260209 tool's code-exec
# filtering, which spends from the same budget; see ASSEMBLY_WEB_SEARCH_MAX_USES.)
CHECKIN_WEB_SEARCH_MAX_USES = max(1, int(os.getenv("AI_CHECKIN_WEB_SEARCH_MAX_USES", "12")))
# Ceiling on client-side tool round-trips (archive lookups) per check-in call —
# bounds the tool loop so a pathological model can't spin the run forever.
CHECKIN_MAX_TOOL_TURNS = max(1, int(os.getenv("AI_CHECKIN_MAX_TOOL_TURNS", "8")))
# Cap on follow-up links PER STORY of a check-in section (the sections are
# story-by-story; enforced in code at parse time).
CHECKIN_MAX_LINKS = max(0, int(os.getenv("AI_CHECKIN_MAX_LINKS", "3")))
# Pre-fetched follow-ups: per target story, how many ingested-since items
# (our own feeds, run or not — keyword/category matched, raw-feed floor) the
# check-in prompt lists before the writer researches. 2026-09-10: the
# follow-ups to an old story routinely sit in our own ingest below the
# edition bar, and the writer spent its web searches rediscovering them; a
# ten-story edition can't afford a search_ingested call per story inside the
# tool-turn budget, so the block guarantees the writer SEES them. 0 = no block
# (the search_ingested tool stays available regardless).
CHECKIN_FOLLOWUPS_PER_STORY = max(0, int(os.getenv("AI_CHECKIN_FOLLOWUPS_PER_STORY", "4")))
# How many days of our own recent check-in sections the writer's prompt
# carries as a RECENT CHECK-INS block (archive_tools.render_recent_checkins_block).
# The topic-cooldown rule ("don't retrace a thread a check-in retold this
# week") used to require a get_edition call per recent day to apply — inside
# the same tool-turn budget as the research itself — so in practice it was
# applied from memory or not at all. 0 = no block (get_edition stays available).
CHECKIN_RECENT_DAYS = max(0, int(os.getenv("AI_CHECKIN_RECENT_DAYS", "7")))
# Cap on supplementary inline links PER BLURB of a news item (2026-08-12: the
# editor wove reviewer-supplied X links into blurbs as [words](url) markdown,
# which shipped raw — blurbs had no link machinery at all. Now they ride the
# same parse-time split as check-in notes; enforced in code, 0 = plain-prose
# blurbs only, with the markup swept to bare words).
BLURB_MAX_INLINE_LINKS = max(0, int(os.getenv("AI_BLURB_MAX_INLINE_LINKS", "2")))
# Roomier PARSE-TIME headroom for the REVISE pass's blurbs (the
# QUICK_TAKES_REVISE_MAX precedent — parser-side only, never the prompt fill):
# a reviewer explicitly asking for several sources woven into one blurb is the
# boss channel, and the 2026-08-27 merge request ("include the link to METR's
# investigation, as well as links to the authors takes … *and* their LessWrong
# post") asked for four — the parse-time sweep silently unlinked two of them
# while the revise note reported all four applied. The revise prompt still
# advertises the daily BLURB_MAX_INLINE_LINKS (with an explicit-reviewer-list
# exception); this cap only stops the parser truncating such a list.
# Normalised to at least BLURB_MAX_INLINE_LINKS; BLURB_MAX_INLINE_LINKS=0
# still turns blurb links off everywhere (provider._revise_blurb_budget).
BLURB_REVISE_MAX_INLINE_LINKS = max(
    BLURB_MAX_INLINE_LINKS, int(os.getenv("AI_BLURB_REVISE_MAX_INLINE_LINKS", "4"))
)

# --- Claude's Vibes (the closing column) ---
# Written by its OWN call (pipeline/vibes.py) after the check-ins and before
# the preview — until 2026-09-27 it was a field of the assembly answer, so its
# writer never saw the check-ins (written later) or what the attach guards
# kept of its own card/ICYMI/release picks, and a reader's "too predictable"
# (the column recycled its openings and theses daily) traced to a writer that
# could not see its own recent columns. Off = no column (the section is
# simply omitted, as on a day the writer declines).
VIBES_ENABLED = _env_bool("AI_VIBES_ENABLED", True)
# The editorial tier by default (Opus 5.6): it is the edition's one
# first-person voice, and one small call a day (cost figures:
# docs/editorial.md, "LLM models and Fable handling"). Back to Fable 5.2:
# AI_VIBES_MODEL=claude-fable-5-2.
VIBES_MODEL = os.getenv("AI_VIBES_MODEL", _default_model_for_stage("assembly"))
# The column's own research budget — no longer shared with the news work.
# Sized for "check the thread you want to pull": who predicted this, the
# other field's result, the date on a forecast.
VIBES_WEB_SEARCH_MAX_USES = max(1, int(os.getenv("AI_VIBES_WEB_SEARCH_MAX_USES", "8")))
VIBES_WEB_FETCH_MAX_USES = max(0, int(os.getenv("AI_VIBES_WEB_FETCH_MAX_USES", "10")))
VIBES_MAX_TOOL_TURNS = max(1, int(os.getenv("AI_VIBES_MAX_TOOL_TURNS", "8")))
# Inline links in the column ([words](url), split at parse into
# Issue.vibes + Issue.vibes_spans like a blurb). 0 = plain prose, markup
# swept to bare words.
VIBES_MAX_INLINE_LINKS = max(0, int(os.getenv("AI_VIBES_MAX_INLINE_LINKS", "6")))
# How many of our own recent SENT columns the writer's prompt carries as a
# RECENT CLAUDE'S VIBES block (archive_tools.render_recent_vibes_block), so
# "don't reuse their openings, structure, or arguments" is checkable. 0 = off.
VIBES_RECENT_EDITIONS = max(0, int(os.getenv("AI_VIBES_RECENT_EDITIONS", "7")))

# --- Quick Takes (shortform quote cards between the news and the closers) ---
# Not a separate system: the scorer flags
# substantive-but-shortform items (a notable tweet, a quote, a one-liner take)
# as ``Item.quick_take`` during normal scoring — those stay candidates even
# below the news threshold — and the assembly editor picks up to
# QUICK_TAKES_MAX of them for the "Quick Takes" section. A day with nothing
# flagged (or picked) simply omits the section. Default 5 (was 3): the
# maintainer's 2026-07-14 reply — "we can have more than three quick takes,
# that is fine!" — and the cap is enforced in code, so no runtime memo could
# honour it (2026-07-24 retro). 7 (was 5, retro 2026-11-27): six of the seven
# drafts of 11-21 → 11-27 sat at the cap of 5 and the maintainer asked for 16
# more cards that week, nine of them posts from accounts we poll or lines he
# quoted from the preview's candidate list, while cutting 4 of the 33
# drafted. The prompt still says an empty section beats a padded one.
QUICK_TAKES_MAX = max(0, int(os.getenv("AI_QUICK_TAKES_MAX", "7")))
# How much of a post a card quotes (chars; a longer post is cut at a word
# boundary with an ellipsis). 400 until 2026-09-21, when the maintainer asked
# for the tweets whole: X long posts run to ~4000 chars and the old cap cut
# most of them mid-thought. 4000 (was 2000, retro 2026-12-11): a card asked
# for "in full" was still cut at 2000 twice in three days (a ~2,500-char
# LessWrong take, a lab CEO's statement that ended "but I mainly…"), and both
# times the revise editor could only warn that the copy it was shown stopped
# mid-sentence. The prompts still ask for an excerpt of a long post, so this
# binds only a card the editor or the reviewer runs whole. The card keeps the
# author's own line breaks (``assemble._clean_lines``), and the editors see
# a post at the same cap. It is also the longest quote the audio edition
# speaks as one segment (AUDIO_MAX_SCRIPT_CHARS, below). 9000 (was 4000,
# retro 2026-12-18): the maintainer asked for no length cap on a card ("rely
# entirely on our editors to determine length") after a long post reached
# the editors cut before the last paragraph he wanted kept. How long a card
# runs is the editors' call through "excerpt"; what is left here is not an
# editorial limit but the audio's: a quote is one request to the speech
# engine, and ElevenLabs' documentation gave two per-request ceilings for
# our voice model when read on 2026-12-18 (100,000 characters on its models
# page, 10,000 in a search summary of the same docs), so this stays under
# the smaller. Lifting it altogether means splitting a long quote across
# requests in ``audio/tts.py`` first. Floor 100 so a typo can't blank every
# card.
QUICK_TAKE_QUOTE_MAX_CHARS = max(
    100, int(os.getenv("AI_QUICK_TAKE_QUOTE_MAX_CHARS", "9000"))
)
# Cap on a reviewer-driven revise REPLACEMENT of the quote cards. Deliberately
# looser than the editor's own daily pick cap: the reviewer explicitly listing
# takes is the boss channel ("add these two as quick takes" on a 3-card day
# must not silently truncate back to 3). Normalised to at least QUICK_TAKES_MAX.
# 10 (was 6, retro 2026-10-02): a reviewer adding three or four posts to a
# five-card draft ran past 6, and the editor lists additions LAST, so the cut
# fell on exactly the cards the reviewer asked for — @dioscuri on 09-28,
# @deanwball on 09-29 and again on 10-01, each reported "added" by the revise
# note and absent from the sent edition. The parser now files an anomaly
# whenever this cap still cuts (``provider._parse_revise_quick_takes``).
# 12 (was 10, retro 2026-11-27) keeps the same five cards of room above the
# daily cap now that it is 7: on 11-21 he added five to a five-card draft and
# the revise note read "exactly at the cap".
QUICK_TAKES_REVISE_MAX = max(
    QUICK_TAKES_MAX, int(os.getenv("AI_QUICK_TAKES_REVISE_MAX", "12"))
)
# How many recent editions' Quick-Take URLs the editor is told not to repeat.
QUICK_TAKES_DEDUP_LOOKBACK = max(0, int(os.getenv("AI_QUICK_TAKES_DEDUP_LOOKBACK", "14")))
# Gentle author rotation for Quick Takes (the maintainer's 2026-07-29 review
# ask): authors quoted in a SENT edition's Quick Takes within this many days
# are listed to the editor as voices to prefer avoiding — a soft nudge, not a
# hard ban (an exceptional take still clears it). 0 disables the list.
QUICK_TAKES_AUTHOR_COOLDOWN_DAYS = max(
    0, int(os.getenv("AI_QUICK_TAKES_AUTHOR_COOLDOWN_DAYS", "4"))
)

# "In Case You Missed It": how many OLDER pieces (a paper / essay / report
# whose salience has risen since it was published; one an edition already
# covered only over a higher bar still) the assembly editor may add per
# issue. The bar is deliberately
# extraordinary — most days the section is empty and hidden; a few entries a
# month is the expected rate. 0 turns the section off at the source (assembly
# and revise write nothing); the renderers stay a pure read of what an edition
# stored, so a section already shipped keeps rendering in the archive.
ICYMI_MAX = max(0, int(os.getenv("AI_ICYMI_MAX", "2")))
# Cap on a reviewer-driven revise REPLACEMENT of the section — roomier than
# the editor's daily cap for the same reason as QUICK_TAKES_REVISE_MAX (the
# reviewer explicitly listing pieces is the boss channel). Normalised to at
# least ICYMI_MAX; 0 when the section is off.
ICYMI_REVISE_MAX = (
    max(ICYMI_MAX, int(os.getenv("AI_ICYMI_REVISE_MAX", "3"))) if ICYMI_MAX > 0 else 0
)

# "Notable AI Releases": how many one-line release entries (a model, an open
# weights drop, an image/video/audio model, a price cut that moves the cost
# frontier) the assembly editor may list per issue — the section sits between
# the news and the Quick Takes and is hidden when empty. Each entry is a
# standardised line (name → announcement, launch thread, Artificial Analysis
# score, cached/in/out cost, a one-clause note); the stories and cards carry
# the detail. 0 turns the section off at the source (assembly and revise write
# nothing); the renderers stay a pure read of what an edition stored.
RELEASES_MAX = max(0, int(os.getenv("AI_RELEASES_MAX", "6")))
# Cap on a reviewer-driven revise REPLACEMENT of the section — roomier than
# the daily cap (the ICYMI_REVISE_MAX precedent). At least RELEASES_MAX; 0
# when the section is off.
RELEASES_REVISE_MAX = (
    max(RELEASES_MAX, int(os.getenv("AI_RELEASES_REVISE_MAX", "8")))
    if RELEASES_MAX > 0 else 0
)
# Updates to a release a PAST edition listed (a score or price published
# since, a correction), which /releases shows under the original line once
# this edition is sent: at most this many an edition, on assembly or revise,
# beside the day's own lines. 0 turns updates off; so does RELEASES_MAX=0.
RELEASE_UPDATES_MAX = (
    max(0, int(os.getenv("AI_RELEASE_UPDATES_MAX", "3"))) if RELEASES_MAX > 0 else 0
)
# How many of the highest-scored news candidates the assembly editor leaves
# out get a few-word reason ("passed_over") — reviewer-only, rendered under
# each entry of the preview's REJECTED STORIES appendix (2026-10-25: a
# relevance-96 Anthropic post sat there unexplained, the morning after the
# lead's blurb had linked it). The appendix is score-ordered and runs to a
# few hundred entries, so this covers the top of it — the part a reviewer
# reads. 0 turns it off (the prompt asks for none, the parser keeps none).
PASSED_OVER_MAX = max(0, int(os.getenv("AI_PASSED_OVER_MAX", "20")))

# --- Funding and Fellowships (docs/funding.md) --------------------------------
# Opportunities a reader can apply to, listed once when first read and once
# before they close; /grants lists every one an edition published. A date is
# printed only when our own code found it written out (day, month, year, or
# the end of a named month or year) in a
# sentence of the opportunity's own page as our fetch received it
# (funding.deadline_sentence).
#
# The daily step and the edition's section. Off = no reads, no section; the
# /grants page still serves what earlier editions listed.
FUNDING_ENABLED = _env_bool("AI_FUNDING_ENABLED", True)
# The search agent's leads (one web-search call a scheduled run, about $3 a
# month: docs/editorial.md). On by default since 2026-12-08, the maintainer's
# yes once the reads had been checked by hand: live it found 13 leads in a
# minute where a day's reporting carries one or two, and with it off a page
# we couldn't read is retried only when reporting names it again. Off = our
# own ingest's leads only.
FUNDING_SCOUT_ENABLED = _env_bool("AI_FUNDING_SCOUT_ENABLED", True)
# Where the scout starts looking: directories that list open opportunities.
# Comma-separated http(s) URLs; anything else is dropped.
FUNDING_SCOUT_DIRECTORIES = [
    u.strip() for u in os.getenv(
        "AI_FUNDING_SCOUT_DIRECTORIES", "https://aisafety.com/funding"
    ).split(",") if u.strip().lower().startswith(("http://", "https://"))
]
# Model calls per run (a page read is one; its repair turn, when the grammar
# refused the first answer, another): the feature's whole spend ceiling.
# Measured 2026-12-07 on nine real pages: 2k to 10k tokens in
# (the page excerpt, its links, the prompt) and a few hundred out at Sonnet's
# $2/$10, about 1.5 cents a read, so 12 is about 18 cents a day at
# most; most days read far fewer. Rechecks of rows we hold are reads like any
# other and come first (docs/funding.md, "Rechecks").
FUNDING_MAX_READS = max(0, int(os.getenv("AI_FUNDING_MAX_READS", "12")))
# First listings per edition, soonest deadline first; the rest wait a day so a
# burst of finds never crowds the edition.
FUNDING_MAX_NEW = max(0, int(os.getenv("AI_FUNDING_MAX_NEW", "5")))
# The closing reminder goes out in the first edition this many days ahead or
# closer: 3 keeps it more than 24 hours before any reading of the closing day
# (docs/funding.md, "Why three days").
FUNDING_REMINDER_DAYS = max(0, int(os.getenv("AI_FUNDING_REMINDER_DAYS", "3")))
# Every open row, dated or not, is read again this often (weekly: a page
# changes slowly, and each read is a model call), at N x (failures + 1) days
# while its reads fail; a lead that read as unclear is read again this long
# after, if it turns up. Rows inside their reminder window are read daily.
# Always more than FUNDING_REMINDER_DAYS (a lower setting is raised to it plus
# one): a reminder goes out only on a day a read confirmed the row, so the next
# routine read is more than the window later, by when that date is no longer
# ahead of an edition (on the last such day it may not yet have passed
# everywhere). At 1 day a read between the reminder and the date could move
# the date later (which re-arms the reminder) and the next read move it back,
# and one date was reminded twice.
def _recheck_days(raw: str, reminder_days: int) -> int:
    return max(1, reminder_days + 1, int(raw))


FUNDING_RECHECK_DAYS = _recheck_days(os.getenv("AI_FUNDING_RECHECK_DAYS", "7"),
                                     FUNDING_REMINDER_DAYS)
# An undated row nothing has confirmed open for this long closes as stale: six
# weekly rechecks' worth of silence, so a page that stopped answering leaves
# /grants within about a month and a half.
FUNDING_STALE_DAYS = max(1, int(os.getenv("AI_FUNDING_STALE_DAYS", "45")))
# A lead that read as closed (or whose opportunity has since closed) is read
# again when it turns up after this long: how next year's round at the same
# address is found, without re-reading it every day.
FUNDING_LEAD_RETRY_DAYS = max(1, int(os.getenv("AI_FUNDING_LEAD_RETRY_DAYS", "30")))
# The read's model: the search tier (Sonnet 5.6), no tools. Extraction against
# text we fetched, checked in code, so it needs no editorial-tier judgement.
FUNDING_READ_MODEL = os.getenv("AI_FUNDING_READ_MODEL", _default_model_for_stage("search"))
# Its effort: "low" is enough to pick the earliest deadline still ahead; our
# code, not the model, finds the sentence that writes it out. ("medium" until
# 2026-12-22, on Sonnet 5.5; on 5.6 "low" gave the same verdicts and deadlines
# as "medium" on five pages, for about 15% less. Back: AI_FUNDING_READ_EFFORT.)
FUNDING_READ_EFFORT = _effort_env("AI_FUNDING_READ_EFFORT", "low")
# Page text the read's model sees: the head of the page plus windows around
# deadline-looking words (about 6k tokens). The sentences are looked for in
# the WHOLE fetched text, so a cut never hides one from the check.
FUNDING_PAGE_CHARS = max(2000, int(os.getenv("AI_FUNDING_PAGE_CHARS", "24000")))
# A page whose text comes to less than this is unreadable (no model call, the
# attempt counted): a page that ships its content in script gives a few dozen
# characters, and a read of those settled one real fund as not_opportunity
# (2026-12-07: 342 KB of HTML, 54 characters of text).
FUNDING_MIN_PAGE_CHARS = max(0, int(os.getenv("AI_FUNDING_MIN_PAGE_CHARS", "300")))
# The last look re-opens a row closed by its date only for a later date at
# most this many days after the old one: an extension. A date further on is
# next year's round, which arrives as a new row through the leads.
FUNDING_EXTENSION_MAX_DAYS = max(0, int(os.getenv("AI_FUNDING_EXTENSION_MAX_DAYS", "45")))
# Each call of the step is cut at its ceiling or at what is left of the step's
# own time budget (pipeline/funding.STEP_TIME_BUDGET_S), whichever is sooner.
# Live on 2026-12-07 a read took 2-12 s and the scout 52 s; the guarded fetch
# stops itself at 60 s. A call cut at its ceiling is a failure (the page or
# the model is tried again later); one cut by the budget is not (the lead
# stays pending, the row is not counted against).
FUNDING_FETCH_TIMEOUT_S = max(1, int(os.getenv("AI_FUNDING_FETCH_TIMEOUT_S", "90")))
FUNDING_READ_TIMEOUT_S = max(1, int(os.getenv("AI_FUNDING_READ_TIMEOUT_S", "120")))
FUNDING_SCOUT_TIMEOUT_S = max(1, int(os.getenv("AI_FUNDING_SCOUT_TIMEOUT_S", "240")))


def has_llm() -> bool:
    """True when a live Anthropic key is configured.

    Used by ``get_provider()`` to choose Claude vs the stub. At runtime the
    pipeline entrypoint calls ``require_llm()`` first, so the stub branch is only
    reachable from the test suite (which nulls the key deliberately).
    """
    return bool(ANTHROPIC_API_KEY)


def require_llm() -> str:
    """Return the Anthropic key, or raise ``ConfigError`` if unset.

    The daily pipeline (``scripts/run_daily.py``) calls this so a real run fails
    fast with a clear message instead of silently using the offline stub.
    """
    if not ANTHROPIC_API_KEY:
        raise ConfigError(
            "ANTHROPIC_API_KEY is not set. The daily pipeline needs a live "
            "Anthropic key for scoring + assembly. Set it in .env."
        )
    return ANTHROPIC_API_KEY


# --- Email / sending --------------------------------------------------------

# The From address itself is MAILGUN_FROM_ADDRESS, read by integuide's
# MailgunClient (see the deploy env templates).
# The maintainer's own address: the ops-panel "send test to me", comment and
# signup alerts, his identity on comments and tips, and the default for the
# addresses below.
MAINTAINER_EMAIL = os.getenv("MAINTAINER_EMAIL", "")

# Where a message from the site's contact form goes (kinds "contact" and
# "source_suggestion"). Production sets the site's public contact address
# there (the maintainer's ask, 2026-12-19, so these stop reaching his own
# inbox). Unset, it is MAINTAINER_EMAIL, as it was before.
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "").strip() or MAINTAINER_EMAIL

# Reply-To on the digest: subscriber replies go here (e.g. admin@integuide.com)
# rather than to the DKIM-aligned From. Empty → no Reply-To header. Needs no
# inbound/MX setup — replies route to wherever this mailbox already lives.
DIGEST_REPLY_TO = os.getenv("DIGEST_REPLY_TO", "")


def has_mailgun() -> bool:
    """True when Mailgun is configured (otherwise MailgunClient logs instead)."""
    return bool(os.getenv("MAILGUN_API_KEY") and os.getenv("MAILGUN_DOMAIN"))


# --- Human-review loop ------------------------------------------------------

# Where the daily preview is sent for review (the maintainer replies to it).
# Defaults to MAINTAINER_EMAIL so a single address works out of the box.
REVIEW_EMAIL = os.getenv("REVIEW_EMAIL") or MAINTAINER_EMAIL
# How long to wait for a reply before the digest sends anyway. Anchored to the
# moment the preview EMAIL goes out (send_preview stamps review_sent_at then),
# so this is the reviewer's real reply time even when ingest/scoring ran long.
# This is the NO-REPLY-YET protection: a recorded reply accelerates past it
# (REVIEW_REPLY_GRACE_MINUTES below). Whatever the deadline lands on, the
# finalize *catch-up* timer (every minute through the review window) picks it
# up within a minute of clearing. finalize refuses to send before the deadline
# unless forced.
REVIEW_WINDOW_MINUTES = int(os.getenv("REVIEW_WINDOW_MINUTES", "60"))
# Earliest editorial-timezone wall-clock time the digest may send, "HH:MM"
# (empty = disabled). The preview pipeline starts at 06:30 Sydney, so on a fast
# morning its email can land ~07:00 — but that would make the email-anchored
# deadline land ~08:00, still ahead of the reviewer's morning. The
# floor raises the deadline to max(email + REVIEW_WINDOW_MINUTES, this time on
# the preview's editorial date), giving a predictable "review by 08:30, sends
# 08:30" morning however early the pipeline finished. A slow pipeline is
# unaffected: the email-anchored deadline is already later than the floor.
REVIEW_DEADLINE_LOCAL_TIME = os.getenv("REVIEW_DEADLINE_LOCAL_TIME", "")
# A LATER wall-clock floor that applies only when NO reviewer reply has been
# recorded, "HH:MM" (empty = disabled → the plain floor above applies either
# way). A silent morning often means the maintainer simply hasn't gotten to the
# preview yet (or is happy with it) — this buys them extra time before the
# digest ships unreviewed (or, for an edition the stub fallback assembled, is
# held instead: review.finalize_issue), while a recorded reply still sends at the earlier
# floor (prod: reply → 08:30, silence → 09:30 Sydney; 10:00 until 2026-09-29,
# 09:00 until 2026-11-22: a reply sent at 08:59 landed at 09:00:17, 26 s
# before that morning's silent send finished, and was not applied).
# The effective no-reply deadline is never earlier than the replied one (max
# of both floors). Keep it at or before the 10:00 primary finalize timer:
# that firing fail-pings the heartbeat when today's edition isn't out yet.
REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME = os.getenv("REVIEW_NO_REPLY_DEADLINE_LOCAL_TIME", "")
# A recorded reply ACCELERATES the deadline (2026-09-01, maintainer ask —
# "sent out quickly after I reply"): once a reply exists, the effective
# deadline is min(the window/floor deadline above, latest reply + this many
# minutes) — the window and floors exist to protect the reviewer's morning,
# and an explicit reply waives that protection. The grace keeps a quick
# follow-up email ("oh, and one more thing") in the same revise pass rather
# than arriving at an already-sent digest; the finalize catch-up timer's tick
# cadence (every minute through the review window) is the other half of the
# reply→send latency. Negative disables the acceleration (a reply then waits
# out the full window/floor, the pre-2026-09 behaviour).
# Since 2026-12-05 (the maintainer's yes to the 12-04 retro) a catch-up tick
# waits the grace out AFTER the floor too: the deadline is then the latest
# reply + grace, not the min. Before, a reply after 08:30 started the revise
# on the next tick, and on 11-28 his second email, 60 s after the first, was
# stored and never applied. The 10:00 primary keeps the min, so the sent-by
# heartbeat never waits on a reply (review._review_deadline).
#
# Why 2 and not 5 (2026-09-05, maintainer ask — "out as soon as it's ready"):
# on 2026-09-05 a reply at 08:20:51 reached subscribers at 08:42:34, and only
# 12m 20s of that 21m 43s was work (11m 13s revise + 41s over-length rewrite +
# 22s broadcast). The rest was waiting: 5 min of grace, then 4m 23s because
# the 08:25:16 tick missed the 08:25:51 deadline by 35 seconds. The 1-min
# cadence fixes the second half; trimming the grace to 2 fixes most of the
# first, while still catching the follow-up email the maintainer does in fact
# send (one landed at 08:45 that morning, 3 min after the send — too late to
# apply either way). Below ~2 the revise starts before a same-thought second
# email can plausibly land, so this is the floor worth holding.
REVIEW_REPLY_GRACE_MINUTES = int(os.getenv("REVIEW_REPLY_GRACE_MINUTES", "2"))
# Mailgun's HTTP webhook signing key (Dashboard → Webhooks; distinct from the
# sending API key). When set, the inbound webhook verifies request signatures;
# when unset, verification is skipped (dev fallback, mirroring MailgunClient).
MAILGUN_WEBHOOK_SIGNING_KEY = os.getenv("MAILGUN_WEBHOOK_SIGNING_KEY", "")
# Reject inbound webhook requests whose Mailgun timestamp is older than this, to
# blunt replay of a captured (timestamp, token, signature) triple. Only enforced
# when a signing key is set. Generous by default so legitimate Mailgun retries
# (which reuse the original timestamp) still land; 0 disables the check.
MAILGUN_WEBHOOK_MAX_AGE_SECONDS = int(os.getenv("MAILGUN_WEBHOOK_MAX_AGE_SECONDS", "900"))


# --- Ops / admin panel ------------------------------------------------------

# Shared-secret token gating the /admin ops panel (manual pipeline runs +
# visibility). When unset the admin API is disabled entirely (endpoints 503),
# so a deploy without this var set never exposes a "send real email" button.
# Generate with: python -c "import secrets; print(secrets.token_urlsafe(32))"
# Both admin tokens are stripped here, as the gate strips a presented token,
# so a stray space or newline in .env can't make a token unusable.
ADMIN_TOKEN = (os.getenv("AINEWS_ADMIN_TOKEN") or "").strip() or None
# A second, read-only token (2026-11-20), so a Claude session or a CI job can
# read costs, counts and the retro/audit exports without holding the token
# that can broadcast to every subscriber. It opens only the look-only routes
# (``admin.require_admin_read``; the list is in docs/review-loop.md#ops-panel),
# gets 403 everywhere else, and every response it gets has its email
# addresses masked. Unset = off. It must differ from ADMIN_TOKEN: if the two
# are equal the whole admin API answers 503 until one changes, because a
# value handed out as "read-only" would otherwise be the full token.
ADMIN_READ_TOKEN = (os.getenv("AINEWS_ADMIN_READ_TOKEN") or "").strip() or None
# A template's placeholder uncommented as-is (``<32+ RANDOM CHARS>``), or any
# short value, would be a token anyone reading the repo knows: it is off.
# Why a set value was turned off, for the admin feature's startup WARNING.
ADMIN_READ_TOKEN_REFUSED = None
if ADMIN_READ_TOKEN and (len(ADMIN_READ_TOKEN) < 32 or "<" in ADMIN_READ_TOKEN):
    ADMIN_READ_TOKEN_REFUSED = "it is under 32 characters or a template placeholder"
    ADMIN_READ_TOKEN = None

# HMAC key for the contact-form anti-spam tokens (ai_news/antispam.py). Mirrors
# the shared-package env var (deploy templates already set it). When unset,
# antispam falls back to a per-process random key — fine for a single worker;
# tokens minted before a restart just verify as forged, which the traps treat
# as neutral (never a silent drop of a real user).
SECRET_KEY = os.getenv("SECRET_KEY") or None


def admin_enabled() -> bool:
    return bool(ADMIN_TOKEN)


def admin_tokens_clash() -> bool:
    """Both admin tokens set to the same value (compared as the gate compares
    a presented token: surrounding whitespace stripped)."""
    return bool(
        ADMIN_TOKEN and ADMIN_READ_TOKEN
        and ADMIN_TOKEN.strip() == ADMIN_READ_TOKEN.strip()
    )


# --- Monitoring / alerting --------------------------------------------------

# Where failure alerts go (the systemd OnFailure email + any future alerts).
# Defaults to MAINTAINER_EMAIL so a single address works out of the box; empty
# disables alert emails (notify_failure.py logs instead).
ALERT_EMAIL = os.getenv("ALERT_EMAIL") or MAINTAINER_EMAIL
# Dead-man's-switch URL (Healthchecks.io or any compatible monitor). When set, a
# scheduled run pings it on success and "<url>/fail" on failure, so the monitor
# alerts if the daily run silently never happens (which OnFailure can't catch).
# Empty → no heartbeat. See ai_news.monitoring.ping_heartbeat.
HEARTBEAT_URL = os.getenv("HEARTBEAT_URL", "").rstrip("/") or None
# /health reports the digest "stale" once this many hours have passed since the
# last issue was sent (informational only — it never fails the health check, so
# staging with its timer disabled stays green). Default: a day plus slack.
HEALTH_MAX_ISSUE_AGE_HOURS = float(os.getenv("HEALTH_MAX_ISSUE_AGE_HOURS", "26"))
# The deployed commit hash, published by mono-deploy's AI News build to a world-readable file
# (the read-only ``monitor`` user can't read the repo checkout — it sits next to
# .env). /health reports it as ``version`` when the file exists; absent (dev,
# tests) the field is simply omitted.
VERSION_FILE = os.getenv("AINEWS_VERSION_FILE", "/var/lib/ainews/version")
# Where a running pipeline publishes its progress for the ops panel to read.
# The panel's own RunManager is in-process, so it can only see runs the panel
# started — through a whole scheduled morning it reported "idle" while the
# systemd timer's run was an hour into ingest. Same directory (and the same
# co-located, single-user deployment) as VERSION_FILE above; see run_state.py.
# Set empty to turn the tracking off.
RUN_STATE_FILE = os.getenv("AINEWS_RUN_STATE_FILE", "/var/lib/ainews/run-state.json")
# Per-unit cooldown between OnFailure alert emails, in minutes (0 = every
# failure emails, the pre-2026-09-05 behaviour). A deterministically-failing
# unit fires OnFailure on every timer tick, and the finalize catch-up ticks
# EVERY MINUTE through the review window — so an unreachable DB at 07:00 would
# put ~180 identical alert emails in the maintainer's inbox before 10:00, which
# buries the one that mattered. The first failure still emails immediately;
# repeats inside the window are counted and folded into the next alert that
# does go out, so nothing is hidden — only de-duplicated. State lives beside
# RUN_STATE_FILE and is best-effort: an unreadable file means the alert is
# sent (and the file rewritten), because a lost alert is far worse than a
# duplicate one; an unwritable one sends too, except that a repeat inside an
# already-armed window is folded uncounted (OBSERVABILITY.md, OPS-7).
ALERT_COOLDOWN_MINUTES = max(0, int(os.getenv("AINEWS_ALERT_COOLDOWN_MINUTES", "30")))
ALERT_STATE_FILE = os.getenv("AINEWS_ALERT_STATE_FILE", "/var/lib/ainews/alert-state.json")


# Public archive floor: hide editions whose ``run_date`` is BEFORE this date from
# every public surface (/archive, /archive/{id}, /api/archive, /api/latest, and
# prev/next neighbours). The earliest editions were lower quality, so we set
# this to keep them out of the public archive without deleting them. Unset/blank
# → show everything (the test default); ISO ``YYYY-MM-DD``.
def _parse_archive_floor(raw: str | None) -> date | None:
    raw = (raw or "").strip()
    if not raw:
        return None
    try:
        return date.fromisoformat(raw)
    except ValueError:
        logger.warning("Invalid ARCHIVE_MIN_RUN_DATE %r — ignoring (showing all)", raw)
        return None


ARCHIVE_MIN_RUN_DATE = _parse_archive_floor(os.getenv("ARCHIVE_MIN_RUN_DATE"))

# --- Pipeline tuning --------------------------------------------------------

# How many recent issues the assembly step checks against for de-duplication.
# 20 ≈ three weeks of daily editions: at the old 10, stories fell out of the
# window while still fresh in the maintainer's mind (GLM-5.2 was re-drafted 12
# editions after we covered its release and rejected as "released a few weeks
# ago" — see EDITORIAL_RETRO.md 2026-07-02).
# Floored at 0: it becomes a SQL LIMIT, and Postgres rejects a negative one
# (a typo'd env would crash assembly; 0 simply disables the dedup).
DEDUP_LOOKBACK_ISSUES = max(0, int(os.getenv("DEDUP_LOOKBACK_ISSUES", "20")))
# How many recent SENT editions the assembly prompt's STORIES DROPPED IN REVIEW
# block covers (draft_snapshot minus final items = reviewer rejections). The
# PREVIOUS EDITION block only reaches one edition back, so a rejection at a
# 2-3 edition gap was invisible and got re-drafted (the Preparedness-team story,
# dropped 2026-08-19 and re-drafted 2026-08-21 — see EDITORIAL_RETRO.md). 7 ≈ a
# week: comfortably past the 2-day candidate window a rejected item can linger
# in, plus slack for the same story re-ingested under a fresh URL.
REVIEW_REJECTED_LOOKBACK_ISSUES = max(
    0, int(os.getenv("REVIEW_REJECTED_LOOKBACK_ISSUES", "7"))
)
# How many entries the preview's REJECTED STORIES appendix lists, highest
# score first; the rest fold into one count line (a maintainer tip, or an
# entry carrying the editor's passed_over reason, is always listed). Uncapped
# it ran to ~340 entries on 2026-10-25. A cap, not a score floor, because the
# scores drift: ~110 of that morning's rejects scored 60+. The revise editor
# still gets the whole pool, so a folded story is pulled in by naming it or
# pasting its URL. 0 = no cap (list everything).
REVIEW_REJECTED_LIST_MAX = max(0, int(os.getenv("REVIEW_REJECTED_LIST_MAX", "40")))
# The same cut for the preview's QUICK TAKE CANDIDATES appendix (2026-11-19,
# the maintainer's ask): the flagged
# pool is listed whole otherwise, ~360 rows over 48 h that morning. Highest
# score first; a CHOSEN card or a maintainer tip always lists; the rest fold
# into one count line. The revise editor still gets the whole pool, so a
# folded post is carded by naming it or pasting its URL. 0 = no cap.
REVIEW_QUICK_TAKE_LIST_MAX = max(
    0, int(os.getenv("REVIEW_QUICK_TAKE_LIST_MAX", "40"))
)
# Item-count envelope for a daily issue. The assembly editor decides the exact
# count within [MIN, MAX] based on how much is genuinely relevant, aiming for
# ~TARGET on a typical day (so the average lands around TARGET). TARGET is 3 /
# MIN is 1 (2026-07-11): the maintainer wants only the day's genuinely
# important 1-10 stories — a quiet day legitimately ships one durable story
# rather than padding to a floor (the old MIN of 3 anchored the editor toward
# filling slots; see the durability bar in ASSEMBLY_SYSTEM_PROMPT step 2).
ISSUE_TARGET_ITEMS = int(os.getenv("ISSUE_TARGET_ITEMS", "3"))
ISSUE_MIN_ITEMS = int(os.getenv("ISSUE_MIN_ITEMS", "1"))
ISSUE_MAX_ITEMS = int(os.getenv("ISSUE_MAX_ITEMS", "10"))
# Normalise the envelope so a typo'd env (e.g. MIN>MAX) can never make the
# assembly prompt self-contradictory — guarantee 1 <= MIN <= TARGET <= MAX.
ISSUE_MIN_ITEMS = max(1, ISSUE_MIN_ITEMS)
ISSUE_MAX_ITEMS = max(ISSUE_MIN_ITEMS, ISSUE_MAX_ITEMS)
ISSUE_TARGET_ITEMS = min(ISSUE_MAX_ITEMS, max(ISSUE_MIN_ITEMS, ISSUE_TARGET_ITEMS))
# Minimum relevance score (0-100) for an item to be eligible for the shortlist.
RELEVANCE_THRESHOLD = int(os.getenv("RELEVANCE_THRESHOLD", "40"))
# The assembly editor also sees, by title and link only, the items the scorer
# rated just under that bar (NEAR_CUT_MIN_SCORE up to RELEVANCE_THRESHOLD - 1)
# in the candidate window, at most NEAR_CUT_MAX of them, highest first, and may
# run one as a story by its id (assemble.near_cut_items). The scorer is a
# cheaper model reading a headline and a summary, so the bar decided what the
# editor ever saw; about 30 items a day fall in this band (the raw feed,
# 2026-12-20), so the list is a few thousand cached prompt tokens, about
# $2.50 a month on the editorial tier. NEAR_CUT_MAX=0 turns it off.
NEAR_CUT_MIN_SCORE = int(os.getenv("AI_NEAR_CUT_MIN_SCORE", "25"))
NEAR_CUT_MAX = max(0, int(os.getenv("AI_NEAR_CUT_MAX", "60")))
# How long (from fetched_at) a scored item stays a candidate — ONE standard for
# every pool: assembly's news candidates, the reviewer's REJECTED STORIES
# appendix, the Quick-Take pool, maintainer picks, and the
# stale-NEW cleanup in scoring. 2 days = every story gets (at least) two
# editions' consideration and the window tolerates a one-day pipeline outage,
# while the rejected appendix stays fresh (2026-07-12: at the old 4 days,
# days-old Manifold swings and score-floored tips — which don't decay by
# competition like ordinary items — kept topping the reviewer's list).
CANDIDATE_WINDOW_DAYS = max(1, int(os.getenv("CANDIDATE_WINDOW_DAYS", "2")))

# --- Engagement signals -------------------------------------------------------
# Post-ingest, best-effort enrichment of Item.engagement with platform signals
# that need their own API call: LessWrong / Alignment Forum karma (GraphQL) and
# arXiv citation counts (Semantic Scholar). Host-matched — items on other hosts
# cost no network. Adapters' native signals (HN points, X likes, Manifold
# activity) and ingest's corroboration ledger are unaffected by this flag.
ENGAGEMENT_ENRICH_ENABLED = _env_bool("ENGAGEMENT_ENRICH_ENABLED", True)
# Optional Semantic Scholar API key (free: https://www.semanticscholar.org/product/api).
# Unset, the citation batch call rides S2's globally shared unauthenticated rate
# pool, which 429s under load regardless of our own request rate — the key moves
# us to a dedicated per-key allowance, the only durable fix for a shared-pool 429.
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip() or None
# Reconsideration floor for the daily LW/AF karma refresh
# (enrich.refresh_recent_karma): a LessWrong/Alignment Forum post we passed
# on (scorer-DROPPED, or a candidate that aged out unrun) inside
# LW_KARMA_RECONSIDER_DAYS whose refreshed karma reaches this floor AND has
# at least doubled since we last judged it goes back to NEW for
# a fresh scoring pass — forum karma is the research community's own review,
# and it accumulates over days, so "we passed, then it blew up" deserves a
# second look. 50 is a strong post on the AF mirror and a solid one on
# LessWrong proper. 0 disables resurrection (the refresh itself still keeps
# karma current for the assembly editor's still-candidate items).
LW_KARMA_RECONSIDER_MIN = max(0, int(os.getenv("LW_KARMA_RECONSIDER_MIN", "50")))
# The same floor for a shortform *comment* (a LessWrong Quick Take — the
# lesswrong_shortform adapter's items, whose URLs carry a commentId). Quick
# Takes run on a smaller karma scale than posts: 20 is a take the community
# clearly rated worth reading, so a scorer-passed take that reaches it (and
# has doubled — the shared bar) gets its second look.
LW_SHORTFORM_RECONSIDER_MIN = max(0, int(os.getenv("LW_SHORTFORM_RECONSIDER_MIN", "20")))
# How far back (days, from fetched_at) the karma refresh reaches for an LW/AF
# post we passed on (scorer-DROPPED, or a candidate that aged out unrun) —
# the reconsideration horizon, wider than the candidate window on purpose
# (2026-10-03, the maintainer's ask: a piece that keeps gaining upvotes on
# its second and third day is still worth considering). Inside
# CANDIDATE_WINDOW_DAYS a post got about one re-read at ~24h, so Swarm
# Scaling — scored 45 (threshold 40) on 09-21, passed over in two days'
# pools, later 285 karma and curated — could never come back. A resurrected
# post re-enters the pools with a fresh candidate window (fetched_at
# re-stamped, the tips precedent), under the same floors and doubling bar.
# Never shorter than the window.
LW_KARMA_RECONSIDER_DAYS = max(
    CANDIDATE_WINDOW_DAYS, int(os.getenv("LW_KARMA_RECONSIDER_DAYS", "5"))
)

# --- LessWrong Quick Takes (sources/lesswrong_shortform.py) -------------------
# The shortform stream is genuinely small (~10-20 top-level takes a day,
# measured live 2026-08-23 after filtering the view's post-comment leak) and
# the user wants every fresh take judged on content, so the floor is
# permissive: 1 keeps anything not downvoted to zero or below (every take
# starts with the author's own vote). The cap bounds a pathological day —
# fresh takes only, highest-karma kept, grace-zone re-reads uncapped (the HN
# rule) — and shouldn't fire at all at real volume. Per-seed-row overrides via
# config {"min_karma": …, "max_items": …}.
LW_SHORTFORM_MIN_KARMA = int(os.getenv("LW_SHORTFORM_MIN_KARMA", "1"))
LW_SHORTFORM_MAX_ITEMS = max(1, int(os.getenv("LW_SHORTFORM_MAX_ITEMS", "80")))

# --- Signup risk gate (ai_news/signup_risk.py) -------------------------------
# Defense-in-depth behind the form-level anti-spam traps: a signup carrying
# bot-wave signals (Tor exit, recently-trapped subnet, subnet burst) degrades
# to confirm-by-email instead of activating immediately. Off = every signup
# stays single opt-in regardless of signals (the traps still apply).
SIGNUP_RISK_ENABLED = _env_bool("SIGNUP_RISK_ENABLED", True)
# Prior same-/24 signups in 24h at which the NEXT signup is gated. The only
# real signups rarely share a /24 in a day; 3 gates the
# fourth and later, and the gate still only costs one confirmation click.
SIGNUP_RISK_BURST_MAX = max(1, int(os.getenv("SIGNUP_RISK_BURST_MAX", "3")))
# The anomaly tripwire (scheduled runs): alert the maintainer when 24h signups
# reach MIN and exceed FACTOR x the trailing 14-day daily average.
SIGNUP_ANOMALY_MIN = max(1, int(os.getenv("SIGNUP_ANOMALY_MIN", "5")))
SIGNUP_ANOMALY_FACTOR = float(os.getenv("SIGNUP_ANOMALY_FACTOR", "3"))
# An expired delivery (Mailgun "old" / code 602: its ~8 h of retries ran out
# without any server refusing the address) is not a hard bounce, so it does
# not unsubscribe the reader by itself (server/review_routes.py). An address
# whose deliveries expired on this many distinct UTC days inside the window
# is treated as unreachable and suppressed like a bounce. Five of seven for a
# daily digest: a receiver's bad week of throttling is survived, an address
# behind a dead server is dropped within the week. The window is UTC calendar
# days ending today (7 = today and the six dates before it), and is never
# shorter than the day count (the rule could not fire).
DELIVERY_EXPIRED_SUPPRESS_DAYS = max(1, int(os.getenv("DELIVERY_EXPIRED_SUPPRESS_DAYS", "5")))
DELIVERY_EXPIRED_WINDOW_DAYS = max(
    DELIVERY_EXPIRED_SUPPRESS_DAYS, int(os.getenv("DELIVERY_EXPIRED_WINDOW_DAYS", "7"))
)
# Reconfirmation (ai_news/reconfirm.py): days a subscriber asked to reconfirm
# has to click before the daily sweep unsubscribes them. The email states the
# date, so changing this mid-campaign moves the sweep away from what readers
# were told.
RECONFIRM_DAYS = max(1, int(os.getenv("RECONFIRM_DAYS", "14")))

# --- Raw feed (the unfiltered second mailing list) ---------------------------
# A daily broadcast of EVERY AI-related item the pipeline ingested — no
# assembly, no curation — for subscribers who plug the links into their own
# tooling (signup lives at the bottom of /sources). Piggybacks entirely on the
# scoring stage: no extra LLM calls, so these knobs only shape the selection.
# No master switch — with zero raw-list subscribers the send is already a
# no-op (nothing emailed, no items stamped).
# The "at all AI-related" floor on the existing 0-100 relevance score. Well
# below RELEVANCE_THRESHOLD on purpose: the digest filters for "worth a
# generalist's time", the raw feed only for "actually about AI" (non-AI Hacker
# News noise scores near zero and drops out here).
RAW_FEED_MIN_SCORE = int(os.getenv("RAW_FEED_MIN_SCORE", "15"))
# How far back an unstamped item may reach and still ride the next raw feed.
# Wider than 24h so an item whose scoring group failed and retried a run later
# still ships (once) instead of falling into the gap between two sends.
RAW_FEED_LOOKBACK_HOURS = max(1, int(os.getenv("RAW_FEED_LOOKBACK_HOURS", "48")))
# Byte budget for the raw-feed email's HTML part, so Gmail shows it whole:
# Gmail hides everything past about 102 KB of HTML behind "[Message clipped]",
# and the uncapped part ran 120-205 KB on five days of the week to 2026-11-10
# (69-75 KB on the two quiet days). Rows are kept, most relevant first, until
# the next would break the budget; one line links the rest to the day's web
# copy ("+N more on the web", /raw/<date>). The text part stays whole. Counted
# on the quoted-printable form of the part (raw_feed.sent_size), which that
# week ran 10% over its UTF-8 size: the one published test found Gmail clips
# on the source size whatever the transfer encoding, so the default is about
# 82 KB of source, a fifth under the limit, and still 12% under it if the
# wire bytes are what counts. It kept the top 172-193 rows of a 292-466-row
# day; each 1000 bytes is about two rows. 0 = no budget (the whole list).
RAW_FEED_HTML_MAX_BYTES = max(0, int(os.getenv("RAW_FEED_HTML_MAX_BYTES", "90000")))
# How far back a source with no stored cursor looks on its first run.
FIRST_RUN_LOOKBACK_DAYS = int(os.getenv("FIRST_RUN_LOOKBACK_DAYS", "3"))
# A 403 to the adapters' httpx fetch retries once through curl_cffi with
# Chrome's TLS handshake (sources.base._browser_tls_get) — the bot walls in
# front of *.substack.com, WordPress.com and ai21 key on the handshake, not
# the headers. Off = the old httpx-only behaviour (and the suite's default).
BROWSER_TLS_FALLBACK = _env_bool("AI_BROWSER_TLS_FALLBACK", True)

# --- MCP server (the ChatGPT plugin / Claude connector) ----------------------
# The public, read-only MCP endpoint at /mcp (server/mcp_routes.py): archive
# search, editions, the raw feed as tools, plus MCP Events — ChatGPT can
# subscribe to `edition.published` and we POST a signed webhook to it when an
# edition is published (ai_news/mcp_events.py). No auth: the data is the
# public archive.
#
# The domain-verification token the OpenAI plugin submission portal shows,
# served at /.well-known/openai-apps-challenge (empty → 404). Not a secret:
# it only proves we control the domain, and the portal reads it publicly. So
# it ships in code: a PR puts the portal's token in OPENAI_APPS_CHALLENGE_TOKEN
# and the next deploy serves it, with no hand edit of the droplet's .env (a
# root step, DEPLOY.md Part 13). An OPENAI_APPS_CHALLENGE env var still wins.
OPENAI_APPS_CHALLENGE_TOKEN = "SDcA8QVkzUj8jOEJz0udNQuRw-Fj9DLbIF_W7UcXznk"
OPENAI_APPS_CHALLENGE = (
    os.getenv("OPENAI_APPS_CHALLENGE") or OPENAI_APPS_CHALLENGE_TOKEN
).strip()
# The delivery loop in the web process (off in the test suite — conftest).
MCP_EVENTS_DISPATCH = _env_bool("MCP_EVENTS_DISPATCH", True)
MCP_EVENTS_POLL_S = max(5, int(os.getenv("MCP_EVENTS_POLL_S", "60")))
# Subscription lifetime we grant (the client refreshes before it ends): the
# requested ttlMs clamped to [min, max]; no request → the default. Never
# unbounded — expiry is how an abandoned subscription retires itself.
MCP_EVENTS_DEFAULT_TTL_S = int(os.getenv("MCP_EVENTS_DEFAULT_TTL_S", str(7 * 24 * 3600)))
MCP_EVENTS_MIN_TTL_S = 3600
MCP_EVENTS_MAX_TTL_S = 30 * 24 * 3600
# A refresh within this long of the last successful callback verification
# skips the challenge (OpenAI: cache verification "for a bounded period").
MCP_EVENTS_VERIFY_CACHE_S = 7 * 24 * 3600
# Challenge POSTs per callback site per minute (all of ChatGPT's callbacks may
# share one site, so this is a ceiling on abuse, not a per-user limit).
MCP_EVENTS_VERIFY_PER_SITE_PER_MIN = int(os.getenv("MCP_EVENTS_VERIFY_PER_SITE_PER_MIN", "120"))
# Callback challenges in flight at once, across every site (each can hold a
# socket for webhooks.TOTAL_TIMEOUT_S); over it, subscribe answers rate_limited.
MCP_EVENTS_VERIFY_MAX_IN_FLIGHT = int(os.getenv("MCP_EVENTS_VERIFY_MAX_IN_FLIGHT", "64"))
# Ceilings on live subscriptions: per callback site (``webhooks.
# callback_site`` — roughly the registrable domain, so one party's domain
# can't crowd out ChatGPT's receiver) and overall (each costs a POST a day).
MCP_EVENTS_MAX_SUBSCRIPTIONS_PER_SITE = int(os.getenv("MCP_EVENTS_MAX_SUBSCRIPTIONS_PER_SITE", "20000"))
MCP_EVENTS_MAX_SUBSCRIPTIONS = int(os.getenv("MCP_EVENTS_MAX_SUBSCRIPTIONS", "100000"))
# Optional allowlist of callback sites (comma-separated, e.g. "chatgpt.com").
# Empty → any public HTTPS host. Once ChatGPT's real callback host is known
# (the "new edition.published subscription" log line), setting this closes
# events to everyone else; existing subscriptions elsewhere are dropped on the
# next delivery pass.
MCP_EVENTS_CALLBACK_SITES = frozenset(
    s.strip().lower() for s in os.getenv("MCP_EVENTS_CALLBACK_SITES", "").split(",") if s.strip()
)
# Concurrent deliveries per callback site (each site gets its own lane, so a
# slow receiver delays only its own subscriptions). ChatGPT's callbacks all
# share one site, so this is its drain rate; raise it if that backlog grows.
MCP_EVENTS_SITE_CONCURRENCY = int(os.getenv("MCP_EVENTS_SITE_CONCURRENCY", "4"))
# Wall-clock bound on one delivery pass (each POST is itself bounded by
# webhooks.TOTAL_TIMEOUT_S): POSTs still in flight at the deadline count as
# timeouts, queued ones wait for the next pass — so no site's backlog can
# delay the next edition for everyone else.
MCP_EVENTS_PASS_DEADLINE_S = 120
# Editions in a row a subscription may fail to receive before it is removed.
MCP_EVENTS_MAX_FAILED_EDITIONS = 3

# --- Maintainer tips (the forward-a-link channel) ----------------------------
# The maintainer forwards links (a tweet, a newsletter item, a page) to the
# tips address; the inbound webhook stores them and the next daily run turns
# each link into a pre-scored, maintainer_pick-flagged candidate item. See
# server/tips_routes.py + ai_news/pipeline/tips.py.
#
# Who may submit tips: comma-separated email addresses. The webhook compares
# the normalized From address against this list; MAINTAINER_EMAIL and
# REVIEW_EMAIL are always allowed, so the list is only needed for extra
# addresses (e.g. a personal address distinct from the review one). Mail from
# anyone else is kept as a contact message, never a tip.
TIPS_ALLOWED_SENDERS = [
    e.strip() for e in os.getenv("TIPS_ALLOWED_SENDERS", "").split(",") if e.strip()
]
# The pre-set relevance score a tip item arrives with (floor — an existing
# item already scored higher keeps its score). Well above RELEVANCE_THRESHOLD
# by design: the maintainer already judged it worth the digest, so the generic
# scorer must never be able to bin it. Inclusion still rests with the assembly
# editor (strong default, not a mandate). Clamped to the 0-100 scale so a
# typo'd env (e.g. 900) can't silently distort the assembly prompt's scores.
TIPS_ITEM_SCORE = min(100, max(0, int(os.getenv("TIPS_ITEM_SCORE", "90"))))
# Per-submission cap on extracted links — bounds a forwarded newsletter's
# link-farm footer (enforced in code after extraction, not just in the prompt).
TIPS_MAX_LINKS = max(1, int(os.getenv("TIPS_MAX_LINKS", "10")))
# web_fetch budget for the tip-extraction call (it opens each bare link to
# write a real headline/summary); 0 disables fetching — extraction then works
# from the URL + email text alone. Only attached on models that support the
# tool (Haiku 4.5 runs without it).
TIPS_FETCH_MAX_USES = int(os.getenv("TIPS_FETCH_MAX_USES", "5"))


# --- Author thank-you notes (see ai_news/pipeline/author_notes.py) -----------
# After the digest ships, draft a short templated "your article was featured
# today" email to the individual authors of the edition's stories — IF a
# published contact address can be found (an LLM discovery step with strict
# only-addresses-the-author-published-themselves rules; no address → no note).
# NOTHING sends to an author without the maintainer's explicit reply approval:
# the drafts are emailed to REVIEW_EMAIL with an approval token, and only the
# notes the reply approves go out (no reply = nothing sends; drafts expire).
# Off by default — turning it on is a deliberate outreach decision, and the
# sending domain below should be set up first (see DEPLOY.md).
AUTHOR_NOTES_ENABLED = _env_bool("AUTHOR_NOTES_ENABLED", False)
# Hard cap on notes drafted per PROPOSE BATCH — in practice per edition, since
# each real broadcast proposes once (a same-day finalize + admin send_all
# rescue pair would each get its own batch; the per-item uniqueness and the
# recipient cooldown keep even that day bounded). 0 = off (the discovery call
# is skipped entirely, not run for zero drafts). Raised 8 → 200 on 2026-08-25:
# the maintainer wants EVERY researcher on a featured paper thanked, and the
# reply-approval gate (nothing sends unread) is the real volume control.
AUTHOR_NOTES_MAX_PER_DAY = max(0, int(os.getenv("AUTHOR_NOTES_MAX_PER_DAY", "200")))
# Every co-author with a published address gets their own note (2026-08-25
# reviewer ask). 4 → 100 the same day ("all individual researchers on a
# paper"): the discovery prompt is told the cap and the pipeline enforces it
# per item, so it now only bites on a consortium-scale author list.
AUTHOR_NOTES_MAX_PER_ITEM = max(1, int(os.getenv("AUTHOR_NOTES_MAX_PER_ITEM", "100")))
# Don't email the same address again within this many days — a repeatedly-
# featured author must not get a near-identical note every week.
AUTHOR_NOTES_COOLDOWN_DAYS = max(0, int(os.getenv("AUTHOR_NOTES_COOLDOWN_DAYS", "30")))
# How long a drafted batch stays approvable. "Featured in TODAY's digest" must
# actually be recent — a reply to Tuesday's approval email can't fire Thursday.
AUTHOR_NOTES_APPROVAL_MAX_AGE_HOURS = max(
    1, int(os.getenv("AUTHOR_NOTES_APPROVAL_MAX_AGE_HOURS", "48"))
)
# Read the approval reply with an LLM before falling back to the word-list
# parser (``author_notes.parse_approval``). The parser only knows the shapes
# somebody thought to enumerate, and on 2026-09-05 it abstained on a plain
# "Sounds good!" — nothing sent, and the maintainer was told no approval had
# arrived. The LLM reads the reply as written (casual approvals, exclusions in
# prose, "send them but drop the blurb quote") and may rewrite the drafts it is
# told to change. Off → the parser alone, exactly as before; with no API key
# (tests) the stub returns no reading and the parser decides anyway.
AUTHOR_NOTES_LLM_APPROVAL = _env_bool("AUTHOR_NOTES_LLM_APPROVAL", True)
# The model that reads it. A short judgement call over a handful of drafts, so
# the search/scoring tier (Sonnet 5.6) —
# the editorial-notes precedent. Cents per reply; never batched (it is on the
# maintainer's critical path).
AUTHOR_NOTES_APPROVAL_MODEL = os.getenv(
    "AI_AUTHOR_NOTES_APPROVAL_MODEL", _default_model_for_stage("search")
)
# Ceiling on a rewritten note body, in characters. A revised draft longer than
# this is refused (nothing sends, the maintainer is asked again) rather than
# cold-emailed — the drafts run ~800-1500 chars.
AUTHOR_NOTES_EDIT_MAX_CHARS = max(200, int(os.getenv("AUTHOR_NOTES_EDIT_MAX_CHARS", "4000")))

# Dedicated Mailgun sending domain for the notes (e.g. stories.news.integuide.com)
# so cold-outreach complaints can't drag the digest domain's reputation. Unset →
# the notes send from the main MAILGUN_DOMAIN (fine for testing; set it for
# real use — DEPLOY.md has the DNS/webhook steps). The Mailgun API key is
# account-level, so the one key covers both domains.
AUTHOR_NOTES_MAILGUN_DOMAIN = os.getenv("AUTHOR_NOTES_MAILGUN_DOMAIN", "").strip()
# From address for the notes; empty → "Integuide AI News <editor@<domain>>".
AUTHOR_NOTES_FROM = os.getenv("AUTHOR_NOTES_FROM", "").strip()
# Where an author's reply lands ("you can reply directly to reach the editor").
AUTHOR_NOTES_REPLY_TO = os.getenv("AUTHOR_NOTES_REPLY_TO") or MAINTAINER_EMAIL
# Search/fetch budgets for the address-discovery call (search tier; headroom
# for the 20260209 tool's code-exec filtering — see ASSEMBLY_WEB_SEARCH_MAX_USES).
# Each co-author's page is its own search + fetch, and a starved budget
# degrades to a silent zero-note day. Since 2026-08-25 the call runs ONCE PER
# STORY (not once per batch), so these are per-paper budgets, scaled with the
# 100-co-author cap: ~1 search + ~1 fetch per author plus the filtering
# overhead. Ceilings, not spend — a three-author post uses a handful.
AUTHOR_NOTES_WEB_SEARCH_MAX_USES = max(
    1, int(os.getenv("AUTHOR_NOTES_WEB_SEARCH_MAX_USES", "150"))
)
AUTHOR_NOTES_FETCH_MAX_USES = max(0, int(os.getenv("AUTHOR_NOTES_FETCH_MAX_USES", "120")))
# How many per-story discovery calls run at once. Spend envelope to watch in
# /admin/api/costs (stage ``author_notes``): the search fee alone can reach
# ~150 × $0.01 per story if the 20260209 tool's filtering eats the budget —
# the ceiling is ~$15/edition on a 10-story day against a typical few cents.
AUTHOR_NOTES_DISCOVERY_CONCURRENCY = max(
    1, int(os.getenv("AUTHOR_NOTES_DISCOVERY_CONCURRENCY", "3"))
)


def author_notes_enabled() -> bool:
    """True when the feature is on AND an approval channel exists.

    ``REVIEW_EMAIL`` is required because approval-by-reply is the only path to
    an actual send — with no reviewer address the drafts could never be
    approved, so the discovery call would be pure spend.
    """
    return AUTHOR_NOTES_ENABLED and bool(REVIEW_EMAIL)


# --- Roundup explosion (see ai_news/pipeline/roundups.py) -------------------
# Sources whose seed config carries {"roundup": true} (Transformer Weekly,
# Import AI, Good Ancestors) publish multi-story roundup issues; each ingested
# issue is unpacked by a search-tier extraction call into its individual
# stories as ordinary NEW candidates, alongside the issue item itself.
ROUNDUP_EXTRACT_ENABLED = _env_bool("ROUNDUP_EXTRACT_ENABLED", True)
# Per-issue cap on extracted stories (enforced in code after extraction, not
# just in the prompt) — bounds a link-heavy weekly's dozens of one-liners.
# The model lists them most substantive first, so the cap cuts the tail. What
# it protects: every extract is scored, and those over the threshold join the
# editor's candidate pool for two days, which the editors' model pays for on every
# assembly and revise; and one issue can't bury a day's pool (Transformer
# Weekly's 11-20 issue carried about 156 links). 20 until 2026-12-05, when
# the selection audit (#1173) found Transformer filling exactly 20 of ~156
# and the maintainer asked to raise it. Only Transformer reaches it today
# (Sentinel and Import AI run about 17 and 5 an issue). At 50, about 30 more
# extracts a week cost cents in scoring and under $1 a month in the editor's
# prompt.
ROUNDUP_MAX_ITEMS = max(1, int(os.getenv("ROUNDUP_MAX_ITEMS", "50")))
# web_fetch budget for the extraction call (it opens the issue's URL — the
# feed usually carries only a teaser); 0 disables fetching, leaving the model
# the teaser alone. Only attached on models that support the tool (Haiku 4.5
# runs without it).
ROUNDUP_FETCH_MAX_USES = int(os.getenv("ROUNDUP_FETCH_MAX_USES", "3"))


def tips_allowed_senders() -> set[str]:
    """The normalized set of addresses allowed to submit tips.

    Computed at call time (not import time) so tests can monkeypatch the
    config attributes. Normalization matches the webhook's treatment of the
    From address (integuide.email.normalize_email — lowercases + de-aliases),
    so gmail dots/plus-tags can't lock the maintainer out.
    """
    from integuide.email import normalize_email

    raw = [*TIPS_ALLOWED_SENDERS, MAINTAINER_EMAIL, REVIEW_EMAIL]
    return {normalize_email(a) for a in raw if a and a.strip()}


# --- General web-search adapter (the wide-net scout) ------------------------
# How many distinct web searches Claude may run per daily scout pass. Each
# "use" is one billed web_search query (~$10/1k — negligible at these volumes);
# more uses = more angles covered (capabilities / safety / governance / labs).
# Raised 6→20 (2026-08-11, "let it google freely"): the 20260209 search tool's
# dynamic result-filtering runs via code execution and spends from this same
# budget, so the old cap left scouts reporting "server tool use limit exceeded"
# after only 2-3 real searches (the 2026-08-10 Chinese-labs + Artificial
# Analysis zero-item mornings). Worst case fully spent ≈ $0.20/scout/day.
WEB_SEARCH_MAX_USES = max(1, int(os.getenv("WEB_SEARCH_MAX_USES", "20")))
# Upper bound on items the scout returns into scoring. Kept modest because every
# returned item becomes a scored Item; the assembly pass makes the editorial cut.
WEB_SEARCH_MAX_RESULTS = max(1, int(os.getenv("WEB_SEARCH_MAX_RESULTS", "15")))

# --- Hacker News adapter ----------------------------------------------------
# HN's front page is high-signal but noisy (most stories aren't about AI), so the
# adapter bounds what enters scoring two ways: a minimum points/upvotes floor (only
# stories with real traction) and a per-run item cap (keep the highest-voted). The
# relevance scorer then judges the survivors' headlines like every other source —
# headlines are short, so no separate pre-triage is needed. Uses the read-only
# Algolia HN search API (no key). A seed row may override either bound via
# config["min_points"] / config["max_items"].
HACKERNEWS_API_BASE = os.getenv("HACKERNEWS_API_BASE", "https://hn.algolia.com/api/v1").rstrip("/")
HACKERNEWS_MIN_POINTS = max(0, int(os.getenv("HACKERNEWS_MIN_POINTS", "100")))
HACKERNEWS_MAX_ITEMS = max(1, int(os.getenv("HACKERNEWS_MAX_ITEMS", "50")))

# --- Manifold market-swing monitor (component 11) ---------------------------

# Master switch. When off, the daily run skips the Manifold tracking step
# entirely (no API calls, no snapshots, no swing items).
MANIFOLD_ENABLED = _env_bool("MANIFOLD_ENABLED", True)
# Read-only public API (no auth/key needed for GET endpoints).
MANIFOLD_API_BASE = os.getenv("MANIFOLD_API_BASE", "https://api.manifold.markets/v0").rstrip("/")
# Comma-separated Manifold topic slugs to discover markets from.
MANIFOLD_TOPIC_SLUGS = [
    s.strip() for s in os.getenv(
        "MANIFOLD_TOPIC_SLUGS", "ai,technical-ai-timelines,ai-safety"
    ).split(",") if s.strip()
]
# Flagship model-family names to ALSO search for during discovery, so a market
# that names a specific model but ranks below the popularity cut of the plain
# topic browse still gets tracked. The term search is constrained to the AI
# topic slugs above (not a bare web-wide term search) so an ambiguous name —
# "Gemini" (zodiac/crypto), "GPT" — can't pull non-AI markets into the tracked
# set. Empty string disables the term pass.
MANIFOLD_SEARCH_TERMS = [
    s.strip() for s in os.getenv(
        "MANIFOLD_SEARCH_TERMS", "Claude,GPT,Gemini,Grok,Llama"
    ).split(",") if s.strip()
]
# Web-search budget for the swing-explanation call (was a hardcoded 4 —
# headroom for the 20260209 tool's code-exec filtering, which spends from the
# same budget; see ASSEMBLY_WEB_SEARCH_MAX_USES). Raised 8→16 2026-08-21
# alongside the scoped-scout seed budgets: their failures showed the
# filtering alone can spend 9-16 invocations, fully eating an 8-cap before a
# single search runs — and this call has no all-errored retry or anomaly
# note, so an eaten budget just yields a thinner swing explanation.
MANIFOLD_EXPLAIN_WEB_SEARCH_MAX_USES = max(
    1, int(os.getenv("MANIFOLD_EXPLAIN_WEB_SEARCH_MAX_USES", "16"))
)
# Absolute probability move (0-1) over the poll window that counts as a "swing".
# 0.10 = a 10-percentage-point shift day-over-day.
MANIFOLD_SWING_THRESHOLD = float(os.getenv("MANIFOLD_SWING_THRESHOLD", "0.10"))
# Numeric markets (NUMBER/MULTI_NUMERIC/DATE) have no single probability — they
# move via their expected value. A swing is a shift in that estimate worth this
# fraction of the market's value RANGE (max−min bucket), not of the absolute value:
# 0.10 = a tenth of the horizon (~2.5 years on a 2024–2050 timeline). Range-relative
# because a year-valued market's absolute value (~2034) dwarfs any meaningful move.
MANIFOLD_NUMERIC_SWING_PCT = float(os.getenv("MANIFOLD_NUMERIC_SWING_PCT", "0.10"))
# A brand-new multiple-choice answer has no prior odds to move from, so it can't
# be a normal swing — but a new option arriving at ≥ this probability (a new lab
# vaulting into contention) is itself news. Set 0/negative to disable.
MANIFOLD_NEW_ENTRANT_THRESHOLD = float(os.getenv("MANIFOLD_NEW_ENTRANT_THRESHOLD", "0.25"))
# Confidence-milestone crossings: when a market (binary) or answer (multiple-choice)
# crosses into near-certainty (≥ HIGH) or near-impossibility (≤ LOW) for the FIRST
# time, that's a candidate story even if the day's move was small — a gradual climb
# to >90% is news a 10-point swing bar would miss. Fires once per market/answer/band.
# Set HIGH ≥ 1.0 to disable the high side; LOW ≤ 0.0 to disable the low side.
MANIFOLD_MILESTONE_HIGH = float(os.getenv("MANIFOLD_MILESTONE_HIGH", "0.90"))
MANIFOLD_MILESTONE_LOW = float(os.getenv("MANIFOLD_MILESTONE_LOW", "0.10"))
# Don't compare today's odds against a snapshot older than this — after a poll
# gap (API down / monitor off), an older baseline would report a slow drift as a
# sharp daily swing. Beyond this age we re-baseline instead of flagging a swing.
MANIFOLD_MAX_BASELINE_AGE_DAYS = int(os.getenv("MANIFOLD_MAX_BASELINE_AGE_DAYS", "7"))
# Discovery filters: only *track* markets with enough activity to be meaningful
# (Manifold is play-money, so thin markets are easily moved by one bet).
MANIFOLD_MIN_VOLUME = float(os.getenv("MANIFOLD_MIN_VOLUME", "500"))
MANIFOLD_MIN_BETTORS = int(os.getenv("MANIFOLD_MIN_BETTORS", "15"))
# How many markets ONE discovery run (re)tracks: the top N by volume among the
# trackable AI markets it finds. Not a cap on the tracked set: discovery never
# untracks, so a market stays tracked (one free, read-only API call a day)
# until it resolves, and the polled set is the union of every discovery's top
# N minus the resolved. Deliberate: a market that slipped out of the top N is
# still live and can still swing, and its swing detection is the point
# (2026-11-07 audit, ITEM-5: this comment used to call it a cap).
# The count knobs below are floored at 0: they end up as list slices, and a
# negative slice silently keeps everything but the last N rather than nothing.
MANIFOLD_MAX_TRACKED = max(0, int(os.getenv("MANIFOLD_MAX_TRACKED", "80")))
# Re-run market discovery at most this often (days); between runs we just poll
# the already-tracked set. Stored on the manifold source's cursor.
MANIFOLD_DISCOVERY_INTERVAL_DAYS = int(os.getenv("MANIFOLD_DISCOVERY_INTERVAL_DAYS", "7"))
# Cost cap: investigate (LLM + web search) at most this many swings per run,
# largest moves first. The rest are still recorded, just without a reason.
MANIFOLD_MAX_EXPLAIN_PER_RUN = max(0, int(os.getenv("MANIFOLD_MAX_EXPLAIN_PER_RUN", "5")))
# How many tracked markets are flagged `featured` (the most active). The
# public card that showed them was removed 2026-11-15; the ops panel counts them.
MANIFOLD_FEATURED_COUNT = max(0, int(os.getenv("MANIFOLD_FEATURED_COUNT", "6")))
# Concurrency for the daily poll (mirrors the ingest fan-out cap). Floored at 1:
# it sizes an asyncio.Semaphore, and Semaphore(0) never admits anyone — the
# poll would hang the whole daily run (no exception for the step guard to catch).
MANIFOLD_POLL_CONCURRENCY = max(1, int(os.getenv("MANIFOLD_POLL_CONCURRENCY", "8")))


def manifold_enabled() -> bool:
    return MANIFOLD_ENABLED


# --- X / Twitter ingestion (official X API v2, app-only Bearer) -------------

# App-only Bearer Token from console.x.com (your Project's App → Keys & Tokens).
# The adapter only reads public user timelines, so app-only auth is all we need —
# and it sidesteps the known pay-per-use bug where OAuth user-context 401s. With
# no token the X adapter degrades to [] (no calls, no cost), like a flaky feed,
# so the daily run is unaffected until you set this. Kept out of the test suite
# by conftest's hermetic fixture.
X_API_BEARER_TOKEN = os.getenv("X_API_BEARER_TOKEN") or None
X_API_BASE = os.getenv("X_API_BASE", "https://api.x.com/2").rstrip("/")
# Which entities to drop from each timeline. The API's ``exclude`` only supports
# "replies" and "retweets" — quote-tweets are regular posts and are *always* kept.
# Default drops only **retweets** (pure reposts — duplicative + noisy), keeping
# originals + quotes + **replies**. We track per-type cost (see x_ingest_stats)
# so this can be tightened per-account later. Override per source via
# config["exclude"]:  ""=keep retweets too;  "replies,retweets"=originals+quotes only.
X_DEFAULT_EXCLUDE = os.getenv("X_DEFAULT_EXCLUDE", "retweets")
# Hard cap on tweets pulled per account per run — bounds per-account cost on a
# busy day or a first run (the API returns ≤100 per page; we stop at this many).
# 100 = one full page (50 until 2026-11-11: with replies included the busiest
# account sat at 50 on 8 mornings in 14, and what a capped read drops is the
# window's OLDEST posts, which the cursor then passes for good). A read that
# still stops here with more pages left files an "x" anomaly naming the
# account. Worst case is 100 x X_COST_PER_POST_USD = $0.50 per account-day.
X_MAX_TWEETS_PER_ACCOUNT = int(os.getenv("X_MAX_TWEETS_PER_ACCOUNT", "100"))
# Per-request HTTP timeout (seconds) for the X API.
X_FETCH_TIMEOUT = float(os.getenv("X_FETCH_TIMEOUT", "20"))
# Official X API read price per post returned — used only to turn the per-type
# post counts in x_ingest_stats into dollar estimates in the cost report. Update
# if X changes pricing; it doesn't affect what's fetched.
X_COST_PER_POST_USD = float(os.getenv("X_COST_PER_POST_USD", "0.005"))

# --- An X post's pictures (pipeline/media.py; docs/ingestion.md#x-media) ------
#
# The timeline and the status lookup ask X for each post's attached photos,
# videos and GIFs; before scoring, a model looks at each image once and writes
# what it shows, which the scorer and both editors then read beside the post.
# The model that looks. Chosen on 2026-12-18 by reading the same public chart
# posts on Haiku 5.5 and Sonnet 5.5, and moved to Sonnet 5.6 with the tier on
# 2026-12-22 (docs/ingestion.md#x-media has the comparison and the cost); AI_DEFAULT_MODEL overrides it like every stage.
X_MEDIA_READ_MODEL = os.getenv(
    "AI_MEDIA_READ_MODEL", DEFAULT_MODEL_OVERRIDE or MODEL_SONNET)
X_MEDIA_READ_EFFORT = _effort_env("AI_MEDIA_READ_EFFORT", "low")
# Posts read in one pass (the run's, the assembly's, a reply's): the spend
# bound, set well above a normal day (docs/ingestion.md#x-media has the
# counts); past this many the rest are marked "not seen (over the reading
# cap)", and a later pass may try them once more. 0 turns the reading off:
# the editors are still told which posts carry pictures they have not seen.
X_MEDIA_READ_MAX_POSTS = max(0, int(os.getenv("AI_MEDIA_READ_MAX_POSTS", "200")))
# Reads in flight at once, and the whole pass's time limit: what is still
# unread when it runs out is marked "not seen (the reading ran out of time)",
# so a slow model API costs the pictures, never the edition's morning.
X_MEDIA_READ_CONCURRENCY = max(1, int(os.getenv("AI_MEDIA_READ_CONCURRENCY", "6")))
X_MEDIA_READ_BUDGET_S = max(10.0, float(os.getenv("AI_MEDIA_READ_BUDGET_S", "300")))
# One image fetch from X's image host: its timeout, and the largest image taken
# (3.75 MB is 5 MB once base64-encoded, the Messages API's own limit).
X_MEDIA_FETCH_TIMEOUT = float(os.getenv("AI_MEDIA_FETCH_TIMEOUT", "15"))
X_MEDIA_MAX_BYTES = 3_750_000


def x_ingest_enabled() -> bool:
    """True when an X API bearer token is configured (else the adapter no-ops)."""
    return bool(X_API_BEARER_TOKEN)


# --- The audio edition (ai_news/audio; docs/audio.md) -----------------------
#
# Each SENT edition as a podcast episode: one script call, a speech render,
# an MP3 on this box, a row in ``audio_episodes``, ``/podcast.xml``. Built by
# its own timer AFTER the send (scripts/run_audio.py), so it can never hold
# the email.
#
# The speech vendor. ElevenLabs, the voices in ``audio/voices.toml``: what the
# reader's podcast used and what the maintainer listened to before making it
# official. Unset = no episode is built (the tick says so and exits 0) and
# every audio surface is empty. A key scoped to text-to-speech + voices read
# is enough.
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
# "elevenlabs", or "tone": placeholder beeps sized to the text, for a dev box
# or staging run with no key (the script call still runs; no speech is bought).
AUDIO_TTS_BACKEND = os.getenv("AINEWS_AUDIO_TTS", "elevenlabs").strip().lower()
# Where episodes live: ``episodes/`` (the MP3s the web process serves),
# ``cache/`` (rendered segments by content hash, so a rebuild re-buys only
# what changed) and ``work/``. Beside RUN_STATE_FILE on the droplet, owned by
# the app user (mono-deploy creates /var/lib/ainews for it if missing). ~13 MB an
# episode, so about 5 GB a year.
AUDIO_DIR = os.getenv("AINEWS_AUDIO_DIR", "/var/lib/ainews/audio")
# Off: episodes are built and ``/podcast.xml`` serves them, but no page links
# the feed or shows a player, and the feed asks directories not to list it
# (``itunes:block``). On: the site links it, edition pages get a player, and
# the block is dropped. The maintainer's switch, flipped after he has listened
# to our own episodes beside the reader's (docs/audio.md, "Cutover").
AUDIO_PUBLIC = _env_bool("AINEWS_AUDIO_PUBLIC", False)
# The script writer. Opus 5.6 at ``high`` since 2026-12-22 (the maintainer's
# ask); Opus 5.5 before, on which the prompt was tuned by ear over 26 episodes.
# Its own setting, not the editorial tier's. $0.28 to $0.33 an episode in
# production on Opus 5.5, whose prices Opus 5.6 shares: $9 to $10 a month
# (docs/audio.md, "Cost"). ``AI_DEFAULT_MODEL`` moves it for a cheap run.
# Back: AI_AUDIO_SCRIPT_MODEL=claude-opus-5-5.
AUDIO_SCRIPT_MODEL = os.getenv(
    "AI_AUDIO_SCRIPT_MODEL", DEFAULT_MODEL_OVERRIDE or MODEL_OPUS_5_6)
AUDIO_SCRIPT_EFFORT = _effort_env("AI_AUDIO_SCRIPT_EFFORT")
# The listening check: the model that hears each published episode against its
# script, through OpenRouter (audio/listen.py). Chosen by a trial on 2026-12-23
# (docs/audio.md, "The listening check"): about $0.08 an episode, $2.50 a month.
# Empty, or no OPENROUTER_API_KEY, is no check. The privacy page names OpenRouter
# and Google as who hears the episode: a model from anyone else changes that page.
AUDIO_LISTEN_MODEL = os.getenv("AI_AUDIO_LISTEN_MODEL", "google/gemini-helium").strip()
AUDIO_LISTEN_EFFORT = os.getenv("AI_AUDIO_LISTEN_EFFORT", "medium").strip()
# The cost guard against a runaway script: one with more than this outside the
# quick takes' quotes is a failed build, never a render. The quotes are read
# word for word and can't be shortened, so they ride on top (each card once):
# at most QUICK_TAKES_REVISE_MAX x QUICK_TAKE_QUOTE_MAX_CHARS, so with the
# defaults 128,000 chars in all, ~$10.24 of speech (68,000 and ~$5.44 while
# the quote cap was 4000; 44,000 and ~$3.52 at 2000); raising either knob
# raises it. A normal episode is
# ~14,200 (docs/audio.md, "Cost").
AUDIO_MAX_SCRIPT_CHARS = max(1000, int(os.getenv("AI_AUDIO_MAX_SCRIPT_CHARS", "20000")))
# An edition is owed an episode for this long after its send. Bounds what a
# first enable (or a week of the timer being off) can spend: older editions
# are built only by hand (``run_audio.py --date``).
AUDIO_LOOKBACK_DAYS = max(1, int(os.getenv("AINEWS_AUDIO_LOOKBACK_DAYS", "2")))
# Build attempts per edition before the unit fails (one OnFailure email), and
# the wait between them.
AUDIO_MAX_ATTEMPTS = max(1, int(os.getenv("AINEWS_AUDIO_MAX_ATTEMPTS", "3")))
AUDIO_RETRY_MINUTES = max(1, int(os.getenv("AINEWS_AUDIO_RETRY_MINUTES", "15")))
# After that, a failure that asking again may fix (build._outage) is tried every
# AUDIO_SLOW_RETRY_HOURS, at most AUDIO_SLOW_RETRIES times, so an edition doesn't
# wait for a --force when the cause went away by itself. Any other isn't.
AUDIO_SLOW_RETRIES = max(0, int(os.getenv("AINEWS_AUDIO_SLOW_RETRIES", "4")))
AUDIO_SLOW_RETRY_HOURS = max(1, int(os.getenv("AINEWS_AUDIO_SLOW_RETRY_HOURS", "6")))
# The daily run says the timer looks dead when an edition was sent this long ago
# and no tick has looked since (alerts.timer_looks_dead).
AUDIO_TIMER_DEAD_HOURS = max(1, int(os.getenv("AINEWS_AUDIO_TIMER_DEAD_HOURS", "3")))
# A correction to a sent edition rebuilds its episode (the corrected words,
# and the correction read out). At most this many rebuilds an edition.
AUDIO_MAX_REBUILDS = max(0, int(os.getenv("AINEWS_AUDIO_MAX_REBUILDS", "3")))
# Episodes the feed lists, newest first.
AUDIO_FEED_EPISODES = max(1, int(os.getenv("AINEWS_AUDIO_FEED_EPISODES", "90")))
# The send hold (audio/hold.py; docs/audio.md "The send hold"): the morning
# email waits up to this many minutes for its podcast episode, so the two come
# out together (the maintainer's ask, 2026-11-23). 0 is no hold at all: the send
# exactly as it was before. Off until the maintainer sets it; 10 is the
# recommendation: a build is about 4 minutes (script 1m45s, speech 71 s,
# assembly 59 s on 23 Nov), a repair turn and slow speech about 7, and past that
# it is an outage the email shouldn't wait out. Capped at 30.
# A value that isn't a whole number ("", "10m", "10.5") is 0 with a warning,
# never a failed import: every send imports this module.


def _send_hold_minutes() -> int:
    raw = os.getenv("AINEWS_AUDIO_SEND_HOLD_MINUTES", "").strip()
    try:
        return min(30, max(0, int(raw or "0")))
    except ValueError:
        logging.getLogger(__name__).warning(
            "AINEWS_AUDIO_SEND_HOLD_MINUTES=%r is not a whole number of minutes: "
            "no send hold", raw[:20])
        return 0


AUDIO_SEND_HOLD_MINUTES = _send_hold_minutes()


def audio_enabled() -> bool:
    """True when the audio tick can render speech: a vendor key, or the
    placeholder backend."""
    return AUDIO_TTS_BACKEND == "tone" or bool(ELEVENLABS_API_KEY)


# --- Reader comments (ai_news/comments.py, docs/subscribers.md#comments) -----

# The kill switch. Off: existing comments stay visible, the form goes, the
# email's "Read on the web →" line carries the plain edition link instead of
# the reader's signed one, and every post is refused. Comments also stay
# closed without SECRET_KEY: the email link is signed with it, and a
# per-process key would break every link at the next restart.
COMMENTS_OPEN = _env_bool("AINEWS_COMMENTS_OPEN", True)
# One comment's length, after its whitespace is tidied (the textarea's
# maxlength says the same).
COMMENT_MAX_CHARS = max(100, int(os.getenv("AINEWS_COMMENT_MAX_CHARS", "2000")))
# A display name's length (``comment_authors.display_name`` is String(40)).
COMMENT_NAME_MAX_CHARS = 40
# Per author: a burst cap and a daily cap. Only subscribers can post, so these
# bound one person (or one leaked link), not the public.
COMMENT_BURST_MAX = max(1, int(os.getenv("AINEWS_COMMENT_BURST_MAX", "5")))
COMMENT_BURST_WINDOW_S = 600
COMMENT_DAILY_MAX = max(1, int(os.getenv("AINEWS_COMMENT_DAILY_MAX", "10")))
# Site-wide over any 24 hours, visible comments only (a blocked spammer's
# hidden rows don't keep it tripped): a breaker for a flood from many
# subscriptions at once, well above normal comment volume.
# Signup is single opt-in, so a throwaway mailbox gets a link the next
# morning; the per-author cap is what makes each one cheap to absorb.
COMMENTS_SITE_DAILY_MAX = max(1, int(os.getenv("AINEWS_COMMENTS_SITE_DAILY_MAX", "300")))
# Names nobody but the maintainer's own subscription may take: refused when
# the whole name, as a case-blind ASCII skeleton (``comments._skeleton``:
# accents, spaces and punctuation dropped, look-alikes folded), equals one of
# these exactly. Other ways to claim a name are answered by the label beside
# the maintainer's own comments, and by Hide / Block.
COMMENT_RESERVED_NAMES = [
    n.strip() for n in os.getenv(
        "AINEWS_COMMENT_RESERVED_NAMES",
        "Integuide,AI News,Integuide AI News,admin,administrator,moderator,mod,staff,"
        "editor,maintainer,official,support,Claude,Anthropic",
    ).split(",") if n.strip()
]
# The maintainer's own names (the site footer already names him).
COMMENT_MAINTAINER_NAMES = [
    n.strip() for n in os.getenv("AINEWS_COMMENT_MAINTAINER_NAMES", "Hunter Jay,Hunter").split(",")
    if n.strip()
]


# The spam check (comments.check_spam): one call per new comment, after it
# is posted, to a small model (GPT-6 Luna through OpenRouter, priced in
# llm_usage under stage "comment_spam"). A "yes" HIDES the comment, one tap
# to undo on the ops panel; anything else, or no answer, leaves it standing.
# Off, or with no OPENROUTER_API_KEY, nothing is checked.
COMMENT_SPAM_CHECK = _env_bool("AINEWS_COMMENT_SPAM_CHECK", True)
COMMENT_SPAM_MODEL = os.getenv("AINEWS_COMMENT_SPAM_MODEL", MODEL_LUNA).strip()
COMMENT_SPAM_TIMEOUT_S = 30


def comments_open() -> bool:
    """New comments (and the email's link to them) are possible."""
    return COMMENTS_OPEN and bool(SECRET_KEY)


# Comments from readers who aren't subscribers (the maintainer's yes,
# 2026-11-24): a name and a comment on the edition page, no address.
# They show only once the spam check has answered a plain "no" (held until
# then, so a check that is down holds them), so the form exists only while
# the check can run. At most COMMENT_GUEST_PER_ADDRESS_MAX a connection an
# hour, and COMMENT_GUEST_DAILY_MAX a day across the site, held ones counted:
# together they cap what the check can cost. No edit or delete afterwards.
COMMENTS_GUEST = _env_bool("AINEWS_COMMENTS_GUEST", True)
COMMENT_GUEST_PER_ADDRESS_MAX = max(1, int(os.getenv("AINEWS_COMMENT_GUEST_PER_ADDRESS_MAX", "3")))
COMMENT_GUEST_DAILY_MAX = max(1, int(os.getenv("AINEWS_COMMENT_GUEST_DAILY_MAX", "30")))


def guest_comments_open() -> bool:
    """A non-subscriber can post: comments are open, and the spam check
    their comments wait on can run."""
    return (comments_open() and COMMENTS_GUEST and COMMENT_SPAM_CHECK
            and bool(OPENROUTER_API_KEY))


# Mail to the maintainer about reader comments (ai_news/comment_mail.py; the
# maintainer's ask, 2026-12-09: "Could I get emailed whenever a reader
# comments?"). Each comment, on the site or a guest's held for him, is mailed
# to MAINTAINER_EMAIL once its spam check has answered; one the check called
# spam (or the panel hid) is only counted, in the next email or in one email
# at COMMENT_NOTIFY_HIDDEN_HOUR (editorial time) when there was nothing else.
# On by default in production only, so a staging or dev comment never mails
# him; elsewhere each email is logged, not sent.
COMMENT_NOTIFY = _env_bool("AINEWS_COMMENT_NOTIFY", IS_PRODUCTION)
# At most this many of those emails in any hour, every attempt counted (so a
# Mailgun outage is retried a few times an hour); comments past it wait, and
# go together in one email when the hour has room.
COMMENT_NOTIFY_HOURLY_MAX = max(1, int(os.getenv("AINEWS_COMMENT_NOTIFY_HOURLY_MAX", "5")))
COMMENT_NOTIFY_HIDDEN_HOUR = 8
# How often the web process looks for comments to mail besides the moment a
# check answers (a check lost to a restart, a fold waiting on the hour, a
# retry, the morning count). 0 turns the loop off (the suite does).
COMMENT_NOTIFY_SWEEP_S = max(0, int(os.getenv("AINEWS_COMMENT_NOTIFY_SWEEP_S", "300")))


def require_database() -> str:
    """Return ``DATABASE_URL``, or raise ``ConfigError`` if unset.

    There is no silent SQLite fallback at runtime: the app + pipeline require a
    configured database. (Tests pass an explicit ``sqlite://`` URL to
    ``init_db``, so they bypass this.)
    """
    if not DATABASE_URL:
        raise ConfigError(
            "DATABASE_URL is not set. ai_news requires a Postgres database "
            "(e.g. DATABASE_URL=postgresql://user:pass@host:25060/dev_ainews_0"
            "?sslmode=require). SQLite is used by the test suite only."
        )
    return DATABASE_URL


def is_sqlite() -> bool:
    return bool(DATABASE_URL) and DATABASE_URL.startswith("sqlite")
