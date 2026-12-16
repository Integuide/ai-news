"""Replay captured pipeline prompts against a live model and READ ITS REASONING.

The prompt audit's second half: the walkthrough shows what we send; this shows
how a model *understands* it. Point it at a capture directory written by
``WALKTHROUGH_CAPTURE_DIR=<dir> python scripts/walkthrough_email_system.py``
(one ``<stage>.json`` per LLM call — the filled system prompt, the user
message, the prod tool list, model + effort) and it sends each prompt to a
model with visible reasoning, then writes a transcript per stage:

  scripts/output/probe_<backend>_<timestamp>/<stage>.md
      1. the reasoning (Claude: the summarized thinking blocks; an
         OpenAI-compatible reasoning model: its ``reasoning_content``)
      2. every tool call the model attempted, and what this harness answered
      3. the final answer, plus a parse check against the stage's real parser

What to read for: a model that re-reads the same block twice, asks itself
which of two instructions wins, says "I'm not sure whether X counts as Y", or
invents an id/URL — each is a prompt fix, not a model fix. Confusion that
shows up on a cheap model and vanishes on the prod model is still worth
fixing (the prod model pays tokens to resolve it).

Backends (``--backend``):
  claude   (default) the Anthropic SDK, ``thinking: adaptive`` with
           ``display: summarized``. ``--model`` picks the model (default:
           the capture's own prod model per stage — Sonnet 5.5 for scoring /
           memo, the editorial tier (MODEL_EDITORIAL, Fable 5.2) for
           assembly / revise / check-in / Vibes). Server-side
           web_search / web_fetch attach for real when ``--web`` is passed
           (the prod shape; costs a search budget), else are omitted and the
           system prompt keeps describing them — the transcript notes it.
  openai   any OpenAI-compatible chat endpoint (OpenRouter, DeepSeek, a local
           server): ``--base-url`` + ``PROBE_API_KEY`` (or ``OPENROUTER_API_KEY``)
           + ``--model``. Reasoning is read from the response's
           ``reasoning_content`` / ``reasoning`` field (DeepSeek / OpenRouter
           conventions) — nothing else is provider-specific.

Client-side tools (search_archive, search_ingested, get_edition,
get_review_feedback, delegate_research) are declared exactly as the pipeline
declares them, but this harness has no DB behind it: each call is answered
with an honest "(probe harness: no archive available — decide with what you
have)" and the call is logged. So the transcript shows *whether and why* the
model reaches for a tool; it does not show tool results.

Usage:
  python scripts/probe_reasoning.py scripts/output/captures_<date>            # every stage, Claude
  python scripts/probe_reasoning.py <dir> --stages assembly,revise --model claude-sonnet-5-5
  python scripts/probe_reasoning.py <dir> --backend openai \\
      --base-url https://openrouter.ai/api/v1 --model deepseek/deepseek-v4.1-flash
  python scripts/probe_reasoning.py <dir> --dry-run                            # print what would be sent

Cost guard: every run prints a token estimate per stage before sending and
asks for confirmation unless ``--yes``. Nothing here touches the database.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai_news import config  # noqa: E402
from ai_news.llm import provider as prov  # noqa: E402

OUT_ROOT = ROOT / "scripts" / "output"
# Progress lines must land as they happen: a probe turn can run minutes, and
# a piped/buffered stdout hid a 20-minute Sonnet 5 revise stall on the first
# run until the outer timeout killed it.
print = functools.partial(print, flush=True)  # noqa: A001
# Per-request ceiling (seconds). Fable 5.1 answered every editorial stage in
# under 90s; a turn past this is a stall worth seeing, not waiting out.
REQUEST_TIMEOUT_S = 900

# Client tools the pipeline declares (schemas copied from the real definitions
# so the model sees exactly the tool surface it gets in prod).
_CLIENT_TOOL_SPECS: dict[str, dict] = {}


def _client_tool_specs() -> dict[str, dict]:
    if _CLIENT_TOOL_SPECS:
        return _CLIENT_TOOL_SPECS
    from ai_news import archive_tools as at

    for spec in (at._SEARCH_ARCHIVE_TOOL, at._SEARCH_INGESTED_TOOL,
                 at._GET_EDITION_TOOL, at._GET_REVIEW_FEEDBACK_TOOL,
                 prov._DELEGATE_RESEARCH_TOOL):
        _CLIENT_TOOL_SPECS[spec["name"]] = spec
    return _CLIENT_TOOL_SPECS


_TOOL_STUB_ANSWER = (
    "(probe harness: no archive/research backend is attached to this run — "
    "decide with what you have in the prompt.)"
)

# The stage's real parser, so the transcript says whether the answer would
# have shipped. Each returns a short human-readable verdict.


def _check_scoring(text: str) -> str:
    parsed = prov._extract_json(text)
    if not isinstance(parsed, list):
        return f"NOT a JSON array (got {type(parsed).__name__})"
    bad = [d for d in parsed if not isinstance(d, dict) or "item_id" not in d]
    return f"array of {len(parsed)} objects; {len(bad)} without item_id"


def _check_object(text: str, required: tuple[str, ...]) -> str:
    parsed = prov._extract_json(text)
    if not isinstance(parsed, dict):
        return f"NOT a JSON object (got {type(parsed).__name__})"
    missing = [k for k in required if k not in parsed]
    items = parsed.get("items")
    n = len(items) if isinstance(items, list) else "n/a"
    return f"JSON object; items={n}; missing keys={missing or 'none'}"


_CHECKS = {
    "scoring": _check_scoring,
    "assembly": lambda t: _check_object(t, ("subject", "items")),
    "revise": lambda t: _check_object(t, ("subject", "items", "note")),
    "checkin": lambda t: _check_object(t, ("items", "hindsight")),
    "vibes": lambda t: _check_object(t, ("vibes",)),
    "editorial_memo": lambda t: f"{len(t.strip().splitlines())} line(s) of memo text",
}


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


# --- Claude backend -----------------------------------------------------------


async def _run_claude(cap: dict, *, model: str, web: bool, max_turns: int,
                      log) -> tuple[list[str], list[dict], str, dict]:
    """Returns (reasoning_blocks, tool_calls, final_text, usage)."""
    import anthropic

    client = anthropic.AsyncAnthropic()
    tools: list[dict] = []
    omitted = []
    for name in cap.get("tools") or []:
        if name == "web_search":
            if web:
                tools.append(prov._web_search_tool(model, config.ASSEMBLY_WEB_SEARCH_MAX_USES))
            else:
                omitted.append(name)
        elif name == "web_fetch":
            if web:
                t = prov._web_fetch_tool(model, config.ASSEMBLY_WEB_FETCH_MAX_USES)
                if t is not None:
                    tools.append(t)
                else:
                    omitted.append(name)
            else:
                omitted.append(name)
        elif name in _client_tool_specs():
            tools.append(_client_tool_specs()[name])
    if omitted:
        log(f"(server tools omitted on this run — pass --web to attach them: "
            f"{', '.join(omitted)}; the system prompt still describes them)")
    effort = prov._effort_config(model, cap.get("effort") or config.ASSEMBLY_EFFORT)
    kwargs: dict = dict(
        model=model,
        max_tokens=prov._model_max_tokens(model),
        system=[{"type": "text", "text": cap["system"],
                 "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": cap["user"]}],
        thinking={"type": "adaptive", "display": "summarized"},
        **effort,
    )
    if tools:
        kwargs["tools"] = tools
    reasoning: list[str] = []
    calls: list[dict] = []
    usage: dict = {"input": 0, "output": 0, "cache_read": 0}
    final_text = ""
    messages = kwargs["messages"]
    for turn in range(max_turns):
        if turn == max_turns - 1 and tools:
            kwargs["tool_choice"] = {"type": "none"}
        t0 = time.monotonic()
        async with client.messages.stream(**kwargs, timeout=REQUEST_TIMEOUT_S) as stream:
            resp = await stream.get_final_message()
        log(f"turn {turn + 1}: stop_reason={resp.stop_reason} "
            f"({time.monotonic() - t0:.0f}s, in={resp.usage.input_tokens} "
            f"cache_read={getattr(resp.usage, 'cache_read_input_tokens', 0) or 0} "
            f"out={resp.usage.output_tokens})")
        usage["input"] += resp.usage.input_tokens
        usage["output"] += resp.usage.output_tokens
        usage["cache_read"] += getattr(resp.usage, "cache_read_input_tokens", 0) or 0
        texts = []
        results = []
        for block in resp.content:
            btype = getattr(block, "type", None)
            if btype == "thinking" and getattr(block, "thinking", ""):
                reasoning.append(block.thinking)
            elif btype == "text":
                texts.append(block.text)
            elif btype == "tool_use":
                calls.append({"turn": turn + 1, "name": block.name,
                              "input": block.input, "answered": _TOOL_STUB_ANSWER})
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": _TOOL_STUB_ANSWER})
            elif btype in ("server_tool_use", "web_search_tool_result",
                           "web_fetch_tool_result"):
                calls.append({"turn": turn + 1, "name": btype,
                              "input": getattr(block, "input", None)
                              or getattr(block, "name", None),
                              "answered": "(server-side)"})
        final_text = "\n".join(texts)
        if resp.stop_reason == "refusal":
            final_text = f"<refusal: {getattr(resp, 'stop_details', None)}>"
            break
        if resp.stop_reason != "tool_use" or not results:
            break
        messages.append({"role": "assistant", "content": resp.content})
        messages.append({"role": "user", "content": results})
    return reasoning, calls, final_text, usage


# --- OpenAI-compatible backend ------------------------------------------------


def _to_openai_tool(spec: dict) -> dict:
    return {"type": "function", "function": {
        "name": spec["name"], "description": spec.get("description", ""),
        "parameters": spec.get("input_schema", {"type": "object", "properties": {}}),
    }}


async def _run_openai(cap: dict, *, model: str, base_url: str, api_key: str,
                      max_turns: int, log) -> tuple[list[str], list[dict], str, dict]:
    import httpx

    tools = [_to_openai_tool(_client_tool_specs()[n]) for n in cap.get("tools") or []
             if n in _client_tool_specs()]
    omitted = [n for n in cap.get("tools") or [] if n in ("web_search", "web_fetch")]
    if omitted:
        log(f"(no server-side web tools on this backend — {', '.join(omitted)} omitted; "
            f"the system prompt still describes them)")
    messages = [{"role": "system", "content": cap["system"]},
                {"role": "user", "content": cap["user"]}]
    reasoning: list[str] = []
    calls: list[dict] = []
    usage: dict = {"input": 0, "output": 0, "cache_read": 0}
    final_text = ""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if "openrouter" in base_url:
        headers["HTTP-Referer"] = "https://news.integuide.com"
        headers["X-Title"] = "ai_news prompt probe"
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_S) as client:
        for turn in range(max_turns):
            body: dict = {"model": model, "messages": messages}
            if tools and turn < max_turns - 1:
                body["tools"] = tools
            if "openrouter" in base_url:
                body["reasoning"] = {"enabled": True}
            t0 = time.monotonic()
            r = await client.post(f"{base_url.rstrip('/')}/chat/completions",
                                  headers=headers, json=body)
            r.raise_for_status()
            data = r.json()
            choice = data["choices"][0]
            msg = choice["message"]
            u = data.get("usage") or {}
            usage["input"] += u.get("prompt_tokens", 0)
            usage["output"] += u.get("completion_tokens", 0)
            log(f"turn {turn + 1}: finish_reason={choice.get('finish_reason')} "
                f"({time.monotonic() - t0:.0f}s, in={u.get('prompt_tokens')} "
                f"out={u.get('completion_tokens')})")
            rc = msg.get("reasoning_content") or msg.get("reasoning")
            if isinstance(rc, list):  # some providers return reasoning as blocks
                rc = "\n".join(str(b.get("text", b)) if isinstance(b, dict) else str(b)
                               for b in rc)
            if rc:
                reasoning.append(str(rc))
            final_text = msg.get("content") or ""
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                break
            messages.append(msg)
            for tc in tool_calls:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = fn.get("arguments")
                calls.append({"turn": turn + 1, "name": fn.get("name"), "input": args,
                              "answered": _TOOL_STUB_ANSWER})
                messages.append({"role": "tool", "tool_call_id": tc.get("id"),
                                 "content": _TOOL_STUB_ANSWER})
    return reasoning, calls, final_text, usage


# --- Transcript ---------------------------------------------------------------


def _write_transcript(path: Path, cap: dict, *, backend: str, model: str,
                      reasoning: list[str], calls: list[dict], final_text: str,
                      usage: dict, notes: list[str], elapsed: float) -> None:
    check = _CHECKS.get(cap["stage"])
    verdict = "(no parser check for this stage)"
    if check is not None:
        try:
            verdict = check(final_text)
        except Exception as exc:  # the parser raising IS the finding
            verdict = f"parser raised {type(exc).__name__}: {exc}"
    lines = [
        f"# Reasoning probe — stage `{cap['stage']}`",
        "",
        f"- backend: {backend} · model: `{model}` · effort: {cap.get('effort')}",
        f"- captured: {cap.get('captured_at')} · probed: "
        f"{datetime.now(timezone.utc).isoformat()} · {elapsed:.0f}s",
        f"- tokens: in {usage['input']:,} (cache read {usage['cache_read']:,}) · "
        f"out {usage['output']:,}",
        f"- prompt size: system {len(cap['system']):,} chars · user {len(cap['user']):,} chars",
        f"- tools declared: {', '.join(cap.get('tools') or []) or 'none'}",
        f"- parser check on the final answer: **{verdict}**",
    ]
    for n in notes:
        lines.append(f"- note: {n}")
    lines += ["", "## 1. Reasoning (as the model exposed it)", ""]
    if reasoning:
        for i, r in enumerate(reasoning, 1):
            lines += [f"### reasoning block {i}", "", r.strip(), ""]
    else:
        lines += ["(no reasoning text returned — the backend/model hides it)", ""]
    lines += ["## 2. Tool calls", ""]
    if calls:
        for c in calls:
            lines.append(f"- turn {c['turn']} · `{c['name']}` · input: "
                         f"`{json.dumps(c['input'], ensure_ascii=False)[:600]}` → "
                         f"{c['answered']}")
    else:
        lines.append("(none)")
    lines += ["", "## 3. Final answer", "", "```", final_text.strip(), "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# --- Main ---------------------------------------------------------------------


async def _main(args) -> int:
    cap_dir = Path(args.capture_dir)
    caps = sorted(cap_dir.glob("*.json"))
    if not caps:
        print(f"no captures in {cap_dir} — run the walkthrough with WALKTHROUGH_CAPTURE_DIR set")
        return 2
    wanted = set(args.stages.split(",")) if args.stages else None
    selected = [json.loads(p.read_text(encoding="utf-8")) for p in caps]
    selected = [c for c in selected if not wanted or c["stage"] in wanted]
    if not selected:
        print(f"no matching stages (have: {[json.loads(p.read_text())['stage'] for p in caps]})")
        return 2

    def model_for(cap):
        if args.model:
            return args.model
        # The capture records the model of the machine that ran the
        # walkthrough (an AI_*_MODEL override, if it had one); the probe's
        # default is the stage's own default model, which is what the
        # prompts are written for.
        editorial = cap["stage"] in ("assembly", "revise", "checkin", "vibes")
        return config._default_model_for_stage(
            "assembly" if editorial else "scoring")

    print(f"backend={args.backend}  stages={[c['stage'] for c in selected]}")
    total_est = 0
    for c in selected:
        est = _estimate_tokens(c["system"]) + _estimate_tokens(c["user"])
        total_est += est
        print(f"  {c['stage']:<16} model={model_for(c):<22} ~{est:,} input tokens "
              f"(+ reasoning/output)")
    print(f"  ≈ {total_est:,} input tokens across {len(selected)} call(s); output is the "
          f"larger cost on the editorial stages (a Fable 5.2 assembly turn is roughly "
          f"$0.40–1.60 with reasoning — 2x Opus 5.5's $0.20–0.80; Sonnet 5.5 a quarter of it).")
    if args.dry_run:
        return 0
    if not args.yes:
        ans = input("send? [y/N] ").strip().lower()
        if ans != "y":
            print("aborted")
            return 1

    out_dir = OUT_ROOT / f"probe_{args.backend}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for cap in selected:
        model = model_for(cap)
        notes: list[str] = []

        def log(msg, _notes=notes):
            print(f"    [{cap['stage']}] {msg}")
            _notes.append(msg)

        print(f"\n→ {cap['stage']} on {model}")
        t0 = time.monotonic()
        try:
            if args.backend == "claude":
                res = await _run_claude(cap, model=model, web=args.web,
                                        max_turns=args.max_turns, log=log)
            else:
                api_key = os.environ.get("PROBE_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
                if not api_key:
                    print("PROBE_API_KEY (or OPENROUTER_API_KEY) is required for --backend openai")
                    return 2
                res = await _run_openai(cap, model=model, base_url=args.base_url,
                                        api_key=api_key, max_turns=args.max_turns, log=log)
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            (out_dir / f"{cap['stage']}.md").write_text(
                f"# Reasoning probe — stage `{cap['stage']}`\n\nFAILED: {exc}\n",
                encoding="utf-8")
            continue
        reasoning, calls, final_text, usage = res
        path = out_dir / f"{cap['stage']}.md"
        _write_transcript(path, cap, backend=args.backend, model=model,
                          reasoning=reasoning, calls=calls, final_text=final_text,
                          usage=usage, notes=notes, elapsed=time.monotonic() - t0)
        print(f"    transcript: {path}  (reasoning blocks: {len(reasoning)}, "
              f"tool calls: {len(calls)})")
    print(f"\nall transcripts under {out_dir}")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture_dir", help="directory of <stage>.json captures")
    ap.add_argument("--backend", choices=("claude", "openai"), default="claude")
    ap.add_argument("--model", help="override the model for every stage")
    ap.add_argument("--stages", help="comma-separated stage names (default: all captured)")
    ap.add_argument("--web", action="store_true",
                    help="claude backend: attach the real web_search/web_fetch server tools")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1",
                    help="openai backend: the chat-completions base URL")
    ap.add_argument("--max-turns", type=int, default=6,
                    help="tool-call round trips before forcing an answer")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, send nothing")
    ap.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    args = ap.parse_args()
    sys.exit(asyncio.run(_main(args)))


if __name__ == "__main__":
    main()
