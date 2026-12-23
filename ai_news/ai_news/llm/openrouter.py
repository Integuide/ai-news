"""OpenRouter chat completions — GPT-6 Luna for the scouts and scoring.

Since 2026-09-23 the two bulk stages run on OpenAI's GPT-6 Luna through
OpenRouter (``config.SCOUT_OPENROUTER_MODEL`` / ``SCORING_OPENROUTER_MODEL``):
1/20 of Sonnet 5's token price in every category, about level with it on the
Artificial Analysis Intelligence Index at matched effort — so the saving is
spent on reading more (more searches, page fetches, fuller summaries). The
provider calls :func:`chat`; any :class:`OpenRouterError` (a refusal included)
sends that one call back to its Claude model, so the worst case is the old
Sonnet path plus an anomaly note.

Plain httpx on the OpenAI-compatible ``/chat/completions`` endpoint: one POST,
no streaming, OpenRouter's server tools (``openrouter:web_search`` — native
OpenAI search for GPT-6 — and ``openrouter:web_fetch``) run inside it. Wire
facts (OpenRouter docs, read 2026-09-23): the server-tool step budget is a
top-level ``max_tool_calls`` (default and maximum 30, shared by every server
tool); native OpenAI search ignores per-search result caps; a provider policy
block is HTTP 403 with ``error.metadata.error_type == "refusal"`` and is never
retried on another endpoint; a model's own refusal is ``message.refusal`` or
``finish_reason == "content_filter"``; usage follows OpenAI's shape
(``prompt_tokens`` INCLUDING ``prompt_tokens_details.cached_tokens`` /
``cache_write_tokens``). Server-tool counts, as PROBED live 2026-09-23 (the
docs' example says ``server_tool_use``; the wire says otherwise): a native
search reports ``usage.server_tool_use_details.web_search_requests``, an
OpenRouter-engine fetch ``server_tool_use_details.tool_calls_executed``, and a
turn that used no server tool carries no ``server_tool_use_details`` at all.
``usage.cost`` is the real charge, search fees included — and it is what the
ledger records (``pricing.charged_upstream``): ``web_search_requests`` counts
search QUERIES while OpenAI bills per search CALL, so "requests x $0.01"
overstated a live scout's bill ~3.4x.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field

import httpx

from ai_news import config

logger = logging.getLogger(__name__)

_URL = "https://openrouter.ai/api/v1/chat/completions"
# Transient: rate limits, gateway/upstream hiccups. Everything else (400 a bad
# request, 401 a bad key, 402 no credits, a non-refusal 403) is not worth a
# retry — the caller falls back to Claude for the call instead. A TIMEOUT is
# never retried, whoever reports it: the client's own, or a gateway's 408 /
# 504 / 524 (Cloudflare's "origin did not answer in 100 s"), which arrive
# after the upstream already worked, and possibly billed, for as long as it
# could (2026-11-07 audit, LLM-11). 522 stays: it is a failed CONNECT.
_RETRY_STATUSES = frozenset({409, 425, 429, 500, 502, 503, 520, 522, 529})
_RETRIES = 2
_BACKOFF_S = 3.0
_RETRY_AFTER_CAP_S = 30.0


class OpenRouterError(Exception):
    """No usable answer: transport failure, an HTTP error, or an empty reply.

    ``usage`` carries whatever the failed response reported (a refused turn
    still processed its input tokens), so the ledger records it."""

    def __init__(self, message: str, *, usage: dict | None = None):
        super().__init__(message)
        self.usage = usage or {}


class OpenRouterRefusal(OpenRouterError):
    """The provider's policy layer or the model itself declined the request."""


class OpenRouterAccountError(OpenRouterError):
    """A 401 / 402 / non-refusal 403 — a bad key or no credits: every later
    call would fail the same way (the provider's breaker trips at once)."""


@dataclass
class ChatResult:
    text: str
    finish_reason: str | None
    usage: dict = field(default_factory=dict)
    model: str = ""          # the id OpenRouter reports (may be a dated snapshot)
    provider: str | None = None


def web_search_tool() -> dict:
    """OpenRouter's server-side search — OpenAI's native search for GPT-6.
    No per-search knobs: native search ignores them; the call's
    ``max_tool_calls`` is the budget."""
    return {"type": "openrouter:web_search"}


def web_fetch_tool(max_uses: int, max_content_tokens: int) -> dict:
    """OpenRouter's page reader on its own (free) engine, capped per call and
    per page like the Claude editor's ``web_fetch``."""
    return {
        "type": "openrouter:web_fetch",
        "parameters": {
            "engine": "openrouter",
            "max_uses": max_uses,
            "max_content_tokens": max_content_tokens,
        },
    }


def usage_counts(usage: dict) -> dict:
    """OpenRouter/OpenAI usage → the ``llm_usage`` ledger's token columns.

    OpenAI's ``prompt_tokens`` includes the cached and cache-write tokens, so
    the uncached input is what remains; ``completion_tokens`` includes the
    reasoning tokens (billed at the output rate)."""
    usage = usage if isinstance(usage, dict) else {}
    details = usage.get("prompt_tokens_details") or {}
    # The live key (module docstring); the documented one as a fallback.
    stu = usage.get("server_tool_use_details") or usage.get("server_tool_use") or {}

    def _int(d: dict, key: str) -> int:
        try:
            return max(0, int(d.get(key) or 0))
        except (TypeError, ValueError):
            return 0

    cached = _int(details, "cached_tokens")
    written = _int(details, "cache_write_tokens")
    return {
        "input_tokens": max(0, _int(usage, "prompt_tokens") - cached - written),
        "output_tokens": _int(usage, "completion_tokens"),
        "cache_read_tokens": cached,
        "cache_write_tokens": written,
        "web_search_requests": _int(stu, "web_search_requests"),
        # Page reads: ``tool_calls_executed`` counts EVERY server tool call in
        # the turn once any OpenRouter-executed tool (the fetch) ran — a live
        # scout reported 30 searches and 42 executed with a 12-fetch cap — and
        # is absent after searches alone, so reads = executed − searches.
        "web_fetch_requests": (_int(stu, "web_fetch_requests")
                               or max(0, _int(stu, "tool_calls_executed")
                                      - _int(stu, "web_search_requests"))),
    }


def _add_usage(total: dict, more) -> dict:
    """``total`` plus one more reply's usage: numbers summed (nested dicts
    too), anything else the latest. A retried call is billed for every
    attempt the wire reported usage for, so the ledger must carry them all —
    it used to keep only the last failed one, or none once an attempt
    succeeded (LLM-11)."""
    if not isinstance(more, dict):
        return total
    out = dict(total)
    for k, v in more.items():
        cur = out.get(k)
        if isinstance(v, dict):
            out[k] = _add_usage(cur if isinstance(cur, dict) else {}, v)
        elif (isinstance(v, (int, float)) and not isinstance(v, bool)
              and isinstance(cur, (int, float)) and not isinstance(cur, bool)):
            out[k] = cur + v
        else:
            out[k] = v
    return out


def _error_of(payload) -> tuple[str, bool]:
    """(our short description, is_refusal) from an OpenRouter error body."""
    err = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(err, dict):
        return "", False
    meta = err.get("metadata") if isinstance(err.get("metadata"), dict) else {}
    refusal = meta.get("error_type") == "refusal"
    code = meta.get("provider_code") or err.get("code") or ""
    # Only a short token survives into our notes — never free text from the wire.
    return re.sub(r"[^A-Za-z0-9_.-]", "", str(code))[:40], refusal


async def chat(
    *,
    model: str,
    system: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    max_tool_calls: int | None = None,
    effort: str | None = None,
    max_tokens: int = 64_000,
    timeout: float | None = None,
    retries: int = _RETRIES,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ChatResult:
    """One chat completion. Raises :class:`OpenRouterRefusal` on a refusal and
    :class:`OpenRouterError` on anything else that leaves no answer.
    Connection failures and ``_RETRY_STATUSES`` are retried ``retries`` times
    first; a timeout never is (the client's, or a gateway's 408/504/524), nor
    a 200 that carried an ``error`` (it failed mid-generation, after the
    work). A 401/402/non-refusal 403 raises :class:`OpenRouterAccountError`.
    The usage of every attempt is summed into the result or the error.
    ``transport`` is the test seam (an ``httpx.MockTransport``)."""
    key = config.OPENROUTER_API_KEY
    if not key:
        raise OpenRouterError("OPENROUTER_API_KEY is not set")
    body: dict = {
        "model": model,
        "messages": [{"role": "system", "content": system}, *messages],
        "max_tokens": max_tokens,
    }
    if tools:
        body["tools"] = tools
        if max_tool_calls:
            body["max_tool_calls"] = max(1, min(30, int(max_tool_calls)))
    if effort:
        body["reasoning"] = {"effort": effort}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    timeout = timeout or config.OPENROUTER_TIMEOUT_S

    last = "no attempt"
    spent: dict = {}  # every attempt's reported usage, summed
    for attempt in range(retries + 1):
        delay = _BACKOFF_S * (2 ** attempt)
        try:
            async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
                resp = await client.post(_URL, headers=headers, json=body)
        except httpx.TimeoutException as exc:
            # Never retried: a call that ran out a multi-minute timeout would
            # just run it out again, and the Claude fallback is waiting.
            raise OpenRouterError(f"{type(exc).__name__} after {timeout:.0f}s") from None
        except httpx.HTTPError as exc:
            last = f"{type(exc).__name__}"
        else:
            try:
                payload = resp.json()
            except ValueError:
                payload = None
            if resp.status_code == 200 and isinstance(payload, dict) and "error" not in payload:
                return _result(payload, model, spent)
            desc, refusal = _error_of(payload)
            spent = _add_usage(spent, payload.get("usage") if isinstance(payload, dict) else None)
            if refusal:
                raise OpenRouterRefusal(f"refused ({desc or resp.status_code})", usage=spent)
            last = f"HTTP {resp.status_code}" + (f" {desc}" if desc else "")
            if resp.status_code in (401, 402, 403):
                raise OpenRouterAccountError(last, usage=spent)
            if resp.status_code not in _RETRY_STATUSES:
                # A 200 lands here too: an error body on a 200 is a failure
                # mid-generation, so it is not retried either.
                raise OpenRouterError(last, usage=spent)
            retry_after = resp.headers.get("retry-after")
            if retry_after:
                try:
                    delay = min(_RETRY_AFTER_CAP_S, max(delay, float(retry_after)))
                except ValueError:
                    pass
        if attempt < retries:
            logger.info("OpenRouter %s: %s — retrying in %.0fs", model, last, delay)
            await asyncio.sleep(delay)
    raise OpenRouterError(f"{last} after {retries + 1} attempts", usage=spent)


def _result(payload: dict, model: str, spent: dict | None = None) -> ChatResult:
    choices = payload.get("choices") or [{}]
    choice = choices[0] if isinstance(choices[0], dict) else {}
    msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    usage = _add_usage(spent or {}, payload.get("usage"))
    finish = choice.get("finish_reason")
    if msg.get("refusal") or finish == "content_filter":
        raise OpenRouterRefusal(f"the model declined ({finish or 'refusal'})", usage=usage)
    content = msg.get("content")
    if isinstance(content, list):  # content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    text = content if isinstance(content, str) else ""
    if not text.strip():
        raise OpenRouterError(f"empty reply (finish_reason={finish})", usage=usage)
    return ChatResult(
        text=text,
        finish_reason=finish,
        usage=usage,
        model=str(payload.get("model") or model),
        provider=payload.get("provider"),
    )
