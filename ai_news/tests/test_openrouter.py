"""GPT-6 Luna via OpenRouter — the scouts and scoring since 2026-09-23.

The client (``ai_news.llm.openrouter``) against a fake transport, and the two
provider paths against a fake ``openrouter.chat``: Luna answers, reads wider
than the Claude path did, and every failure or refusal re-runs that one call
on Claude with an anomaly note — never a zeroed scout or unscored group that
the old path would have covered.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import httpx
import pytest

from ai_news import config
from ai_news.anomalies import drain_anomalies
from ai_news.llm import openrouter, pricing
from ai_news.llm.provider import ClaudeProvider, ScoreInput

LUNA = "openai/gpt-6-luna"
USAGE = {"prompt_tokens": 10_000, "completion_tokens": 2_000,
         "prompt_tokens_details": {"cached_tokens": 3_000, "cache_write_tokens": 1_000},
         "server_tool_use_details": {"web_search_requests": 7}}


def _messages() -> str:
    return " | ".join(n["message"] for n in drain_anomalies())


def _ok(text: str, **extra) -> dict:
    return {"model": "openai/gpt-6-luna-20260922", "provider": "OpenAI",
            "choices": [{"message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
            "usage": USAGE, **extra}


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setattr(openrouter.asyncio, "sleep", AsyncMock())


def _transport(*responses):
    """Serve ``responses`` (status, json) in order; record each request body."""
    seen: list[dict] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        status, body, *headers = queue.pop(0)
        return httpx.Response(status, json=body, headers=(headers[0] if headers else None))

    return httpx.MockTransport(handler), seen


# --- the client ----------------------------------------------------------------


async def test_chat_sends_tools_budget_and_effort_and_reads_the_reply(key):
    transport, seen = _transport((200, _ok('[{"title": "t"}]')))
    res = await openrouter.chat(
        model=LUNA, system="sys", messages=[{"role": "user", "content": "u"}],
        tools=[openrouter.web_search_tool(), openrouter.web_fetch_tool(12, 6000)],
        max_tool_calls=99, effort="xhigh", transport=transport,
    )
    (body,) = seen
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["tools"][0] == {"type": "openrouter:web_search"}
    assert body["tools"][1]["parameters"] == {
        "engine": "openrouter", "max_uses": 12, "max_content_tokens": 6000}
    assert body["max_tool_calls"] == 30          # OpenRouter's maximum
    assert body["reasoning"] == {"effort": "xhigh"}
    assert res.text == '[{"title": "t"}]' and res.provider == "OpenAI"
    assert res.usage["server_tool_use_details"]["web_search_requests"] == 7


async def test_chat_retries_transient_errors_and_never_a_refusal(key):
    transport, seen = _transport(
        (429, {"error": {"code": 429}}, {"retry-after": "2"}),
        (502, {"error": {"code": 502}}),
        (200, _ok("[]")),
    )
    res = await openrouter.chat(model=LUNA, system="s", messages=[], transport=transport)
    assert res.text == "[]" and len(seen) == 3

    # A policy block is a 403 with error_type "refusal": raised at once, never
    # retried (OpenRouter won't route it elsewhere either), usage kept.
    refusal = {"error": {"code": 403, "message": "blocked",
                         "metadata": {"error_type": "refusal",
                                      "provider_code": "cyber_policy <b>"}},
               "usage": USAGE}
    transport, seen = _transport((403, refusal))
    with pytest.raises(openrouter.OpenRouterRefusal) as exc:
        await openrouter.chat(model=LUNA, system="s", messages=[], transport=transport)
    assert len(seen) == 1 and exc.value.usage == USAGE
    assert "cyber_policyb" in str(exc.value)     # only a sanitised token survives

    # A bad key / no credits is not transient: one request, then out.
    transport, seen = _transport((402, {"error": {"code": 402, "message": "no credits"}}))
    with pytest.raises(openrouter.OpenRouterError, match="HTTP 402"):
        await openrouter.chat(model=LUNA, system="s", messages=[], transport=transport)
    assert len(seen) == 1


async def test_chat_treats_a_model_refusal_and_an_empty_reply_as_no_answer(key):
    declined = _ok("")
    declined["choices"][0]["message"]["refusal"] = "I can't help with that."
    transport, _ = _transport((200, declined))
    with pytest.raises(openrouter.OpenRouterRefusal):
        await openrouter.chat(model=LUNA, system="s", messages=[], transport=transport)
    transport, _ = _transport((200, _ok("  ")))
    with pytest.raises(openrouter.OpenRouterError, match="empty reply"):
        await openrouter.chat(model=LUNA, system="s", messages=[], transport=transport)


async def test_chat_without_a_key_never_calls_out(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", None)
    with pytest.raises(openrouter.OpenRouterError, match="OPENROUTER_API_KEY"):
        await openrouter.chat(model=LUNA, system="s", messages=[])


def test_usage_counts_and_the_luna_price_row():
    counts = openrouter.usage_counts(USAGE)
    # OpenAI's prompt_tokens INCLUDES the cached and cache-write tokens.
    assert counts == {"input_tokens": 6_000, "output_tokens": 2_000,
                      "cache_read_tokens": 3_000, "cache_write_tokens": 1_000,
                      "web_search_requests": 7, "web_fetch_requests": 0}
    assert openrouter.usage_counts({"prompt_tokens": "junk"})["input_tokens"] == 0
    # The wire as probed 2026-09-23: an OpenRouter-engine fetch counts as an
    # executed tool call; the documented "server_tool_use" key still reads.
    fetched = openrouter.usage_counts(
        {"server_tool_use_details": {"tool_calls_requested": 2, "tool_calls_executed": 2}})
    assert (fetched["web_search_requests"], fetched["web_fetch_requests"]) == (0, 2)
    # Once a fetch ran, "executed" counts the searches too: the live scout
    # reported 30 searches and 42 executed under a 12-fetch cap.
    both = openrouter.usage_counts(
        {"server_tool_use_details": {"web_search_requests": 30, "tool_calls_executed": 42}})
    assert (both["web_search_requests"], both["web_fetch_requests"]) == (30, 12)
    assert openrouter.usage_counts(
        {"server_tool_use": {"web_search_requests": 3}})["web_search_requests"] == 3
    r = pricing.rates_for("openai/gpt-6-luna-20260922")
    assert (r.input, r.output, r.cache_read, r.cache_write_5m) == pytest.approx(
        (0.10, 0.50, 0.01, 0.125))
    # 1/20 of Sonnet 5 in every token category.
    s5 = pricing.rates_for("claude-sonnet-5")
    assert r.input * 20 == pytest.approx(s5.input) and r.output * 20 == pytest.approx(s5.output)
    cost = pricing.compute_cost_usd(LUNA, **counts)
    assert cost == pytest.approx((6_000 * 0.10 + 2_000 * 0.50 + 3_000 * 0.01
                                  + 1_000 * 0.125) / 1e6 + 7 * 0.01)


def test_luna_is_the_default_but_needs_the_key():
    # Luna is the scout + scoring default in every environment since
    # 2026-10-08, so the key alone decides whether it goes live — and the
    # suite stays offline because conftest nulls OPENROUTER_API_KEY.
    assert config.MODEL_LUNA == LUNA
    # The default itself, whatever ENVIRONMENT this suite runs under (load_dotenv
    # has already put any .env pin into os.environ, so this check is exact).
    import os
    if "AI_SCOUT_OPENROUTER_MODEL" not in os.environ:
        assert config.SCOUT_OPENROUTER_MODEL == LUNA
    if "AI_SCORING_OPENROUTER_MODEL" not in os.environ:
        assert config.SCORING_OPENROUTER_MODEL == LUNA
    assert config.OPENROUTER_API_KEY is None
    assert config.openrouter_live(config.MODEL_LUNA) == ""


# --- the provider paths --------------------------------------------------------


@pytest.fixture
def luna(monkeypatch, key):
    """A ClaudeProvider with Luna live for both stages and a scripted
    ``openrouter.chat``: ``script`` is a callable(kwargs) → text or exception."""
    monkeypatch.setattr(config, "SCOUT_OPENROUTER_MODEL", LUNA)
    monkeypatch.setattr(config, "SCORING_OPENROUTER_MODEL", LUNA)
    calls: list[dict] = []
    state = {"script": lambda kw: "[]"}

    async def fake_chat(**kw):
        calls.append(kw)
        out = state["script"](kw)
        if isinstance(out, Exception):
            raise out
        return openrouter.ChatResult(text=out, finish_reason="stop", usage=USAGE,
                                     model="openai/gpt-6-luna-20260922")

    monkeypatch.setattr(openrouter, "chat", fake_chat)
    prov = ClaudeProvider(api_key="sk-ant-test")
    return prov, calls, state


def _claude_reply(text: str):
    return NS(content=[NS(type="text", text=text)], stop_reason="end_turn", usage=None)


ROWS = [
    {"title": "Lab ships model", "url": "https://lab.example/post",
     "source_name": "Lab", "summary": "s", "published": "2026-09-22"},
    {"title": "No url", "url": "not-a-url"},
]


async def test_the_luna_scout_reads_wider_and_records_its_cost(luna, monkeypatch):
    prov, calls, state = luna
    state["script"] = lambda kw: json.dumps(ROWS)
    since = datetime(2026, 9, 21, tzinfo=timezone.utc)
    out = await prov.search_web("frontier AI", since, max_uses=16, label="web_search_general")
    assert [r["url"] for r in out] == ["https://lab.example/post"]   # same validation
    (kw,) = calls
    assert kw["model"] == LUNA and kw["max_tool_calls"] == config.SCOUT_OPENROUTER_MAX_TOOL_CALLS
    assert [t["type"] for t in kw["tools"]] == ["openrouter:web_search", "openrouter:web_fetch"]
    assert "Depth:" in kw["system"] and "web_fetch tool" in kw["system"]
    assert f"{config.SCOUT_OPENROUTER_MAX_RESULTS}" in kw["messages"][0]["content"]
    (row,) = prov.drain_usage()
    assert (row["stage"], row["model"]) == ("scout", LUNA)
    assert row["web_search_requests"] == 7 and row["cost_usd"] > 0   # table: no cost given

    # With OpenRouter's usage.cost, the ledger records THAT — the real charge
    # (search queries are not billed searches; pricing.charged_upstream).
    async def charged(**kw):
        return openrouter.ChatResult(text=json.dumps(ROWS), finish_reason="stop",
                                     usage={**USAGE, "cost": 0.0935})

    monkeypatch.setattr(openrouter, "chat", charged)
    await prov.search_web("frontier AI", since, label="web_search_general")
    (row,) = prov.drain_usage()
    assert row["cost_usd"] == 0.0935

    # A refused reply was still billed: its usage rides the exception, cost too.
    async def refused(**kw):
        raise openrouter.OpenRouterRefusal("refused", usage={**USAGE, "cost": 0.004})

    monkeypatch.setattr(openrouter, "chat", refused)
    prov._create_checked = AsyncMock(return_value=_claude_reply(json.dumps(ROWS)))
    await prov.search_web("frontier AI", since, label="web_search_general")
    assert [r["cost_usd"] for r in prov.drain_usage()] == [0.004]
    _messages()
    assert prov.scout_result_cap() == config.SCOUT_OPENROUTER_MAX_RESULTS
    assert not _messages()


async def test_the_luna_scout_gets_one_re_emit_then_falls_back_to_claude(luna):
    prov, calls, state = luna
    replies = ["Here is what I found: nothing structured.", json.dumps(ROWS)]
    state["script"] = lambda kw: replies.pop(0)
    out = await prov.search_web("q", None, label="web_search_general")
    assert len(out) == 1 and len(calls) == 2
    assert "tools" not in calls[1]                  # the repair reads, never searches

    # A refusal: that scout runs on Claude instead, and the reviewer is told.
    calls.clear()
    state["script"] = lambda kw: openrouter.OpenRouterRefusal("refused (cyber_policy)")
    prov._create_checked = AsyncMock(return_value=_claude_reply(json.dumps(ROWS)))
    out = await prov.search_web("q", None, label="web_search_general")
    assert [r["url"] for r in out] == ["https://lab.example/post"]
    assert prov._create_checked.await_args.kwargs["model"] == prov.search_model
    assert (f"the web_search_general scout fell back from {LUNA} to "
            f"{prov.search_model} (refused)") in _messages()


async def test_without_the_key_the_scouts_and_scoring_stay_on_claude(monkeypatch):
    monkeypatch.setattr(config, "SCOUT_OPENROUTER_MODEL", LUNA)
    monkeypatch.setattr(config, "SCORING_OPENROUTER_MODEL", LUNA)
    monkeypatch.setattr(openrouter, "chat", AsyncMock(side_effect=AssertionError("called")))
    prov = ClaudeProvider(api_key="sk-ant-test")
    assert prov.scout_openrouter_model == prov.scoring_openrouter_model == ""
    prov._create_checked = AsyncMock(return_value=_claude_reply(json.dumps(ROWS)))
    assert len(await prov.search_web("q", None)) == 1
    assert prov.scout_result_cap() == config.WEB_SEARCH_MAX_RESULTS


def _scores_for(user: str) -> str:
    ids = re.findall(r"item_id: (\S+)", user)
    return json.dumps([{"item_id": i, "relevance_score": 70, "relevance_reason": "r",
                        "categories": {}} for i in ids])


async def test_luna_scoring_reads_deeper_and_a_failed_group_reruns_on_claude(luna, monkeypatch):
    monkeypatch.setattr(config, "SCORING_OPENROUTER_FETCH_MAX_USES", 4)
    prov, calls, state = luna
    long_summary = "word " * 200                     # 1000 chars: past the Claude path's 600
    items = [ScoreInput(f"i{n}", f"Title {n}", f"https://e.example/{n}", long_summary, "Src")
             for n in range(30)]                       # three groups: 12, 12, 6

    def script(kw):
        user = kw["messages"][0]["content"]
        if "item_id: i12\n" in user:                  # the second group is refused
            return openrouter.OpenRouterRefusal("refused (bio_policy)")
        return _scores_for(user)

    state["script"] = script
    claude = AsyncMock(side_effect=lambda model, system, user, **kw: _scores_for(user))
    prov._complete = claude
    results = await prov.score_items(items)

    assert sorted(r.item_id for r in results) == sorted(i.item_id for i in items)
    assert all(r.relevance_score == 70 for r in results)
    assert len(calls) == 3 and claude.await_count == 1
    assert claude.await_args.args[0] == prov.scoring_model     # the Claude re-run
    kw = calls[0]
    assert kw["tools"][0]["parameters"]["max_uses"] == 4 and kw["max_tool_calls"] == 4
    assert "Reading more:" in kw["system"]
    user = kw["messages"][0]["content"]
    assert "url: <external_content>https://e.example/0</external_content>" in user
    assert long_summary.strip() in user              # the whole stored summary
    assert f"1 of 3 scoring group(s) fell back from {LUNA} to {prov.scoring_model} " \
           "(refused)" in _messages()
    assert {r["stage"] for r in prov.drain_usage()} == {"scoring"}


async def test_an_unparseable_luna_scoring_reply_reruns_on_claude(luna):
    prov, calls, state = luna
    state["script"] = lambda kw: "I think these are all quite relevant."
    prov._complete = AsyncMock(side_effect=lambda model, system, user, **kw: _scores_for(user))
    items = [ScoreInput("a", "T", "https://e.example/a", "s", "Src")]
    (r,) = await prov.score_items(items, use_batch=False)
    assert r.relevance_score == 70
    assert "(unparseable reply)" in _messages()


async def test_the_web_search_adapter_keeps_the_providers_cap(monkeypatch):
    from ai_news.sources import web_search

    many = [{"title": f"T{n}", "url": f"https://e.example/{n}", "published_at": None}
            for n in range(40)]
    fake = NS(search_web=AsyncMock(return_value=many), scout_result_cap=lambda: 30)
    monkeypatch.setattr("ai_news.llm.provider.get_provider", lambda: fake)
    source = NS(key="web_search_general", config={})
    out = await web_search.WebSearchAdapter().fetch_new(source, None)
    assert len(out) == 30


# --- the #686 review: what counts as an answer, and how fast a failure falls back ---


async def test_a_timeout_is_never_retried_and_a_bad_key_is_an_account_error(key):
    seen = []

    def handler(request):
        seen.append(request)
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(openrouter.OpenRouterError, match="ReadTimeout after 5s"):
        await openrouter.chat(model=LUNA, system="s", messages=[], timeout=5,
                              transport=httpx.MockTransport(handler))
    assert len(seen) == 1

    transport, seen = _transport((401, {"error": {"code": 401, "message": "bad key"}}))
    with pytest.raises(openrouter.OpenRouterAccountError, match="HTTP 401"):
        await openrouter.chat(model=LUNA, system="s", messages=[], transport=transport)

    # Every failed reply's usage survives the retries running out, summed.
    transport, _ = _transport(*[(503, {"error": {"code": 503}, "usage": USAGE})] * 3)
    with pytest.raises(openrouter.OpenRouterError) as exc:
        await openrouter.chat(model=LUNA, system="s", messages=[], transport=transport)
    assert exc.value.usage["prompt_tokens"] == 3 * USAGE["prompt_tokens"]


@pytest.mark.parametrize("status", [408, 504, 524])
async def test_a_gateway_timeout_is_never_retried_either(key, status):
    """A gateway's timeout arrives after the upstream worked (and perhaps
    billed) as long as it could; retrying it twice tripled the wait before the
    Claude fallback, like a client timeout would (LLM-11)."""
    transport, seen = _transport((status, {"error": {"code": status}}), (200, _ok("[]")))
    with pytest.raises(openrouter.OpenRouterError, match=f"HTTP {status}"):
        await openrouter.chat(model=LUNA, system="s", messages=[], transport=transport)
    assert len(seen) == 1


async def test_a_200_that_carried_an_error_is_not_retried(key):
    """An error body on a 200 is a failure mid-generation: the work (and its
    bill) already happened, so it goes to the Claude fallback at once, its
    usage kept (LLM-11)."""
    failed = {"error": {"code": 502, "message": "provider error"}, "usage": USAGE}
    transport, seen = _transport((200, failed), (200, _ok("[]")))
    with pytest.raises(openrouter.OpenRouterError, match="HTTP 200") as exc:
        await openrouter.chat(model=LUNA, system="s", messages=[], transport=transport)
    assert len(seen) == 1 and exc.value.usage == USAGE


async def test_a_retried_call_ledgers_every_attempt(key):
    """A failed attempt that reported usage was billed: its usage is added to
    the answer's, not dropped once a retry succeeds (LLM-11)."""
    small = {"prompt_tokens": 100, "completion_tokens": 0, "cost": 0.001,
             "prompt_tokens_details": {"cached_tokens": 40}}
    transport, seen = _transport(
        (503, {"error": {"code": 503}, "usage": small}),
        (200, _ok("[]", usage={**USAGE, "cost": 0.01})),
    )
    res = await openrouter.chat(model=LUNA, system="s", messages=[], transport=transport)
    assert len(seen) == 2
    assert res.usage["prompt_tokens"] == USAGE["prompt_tokens"] + 100
    assert res.usage["prompt_tokens_details"]["cached_tokens"] == 3_000 + 40
    assert res.usage["cost"] == pytest.approx(0.011)
    assert openrouter.usage_counts(res.usage)["cache_read_tokens"] == 3_040


async def test_a_luna_scout_that_ran_no_search_is_no_answer(luna, monkeypatch):
    """[] from a turn that ran no search is a failed search, not a quiet
    morning; rows with no search or page read came from the model's memory.
    Both re-run on Claude. OpenRouter omits the tool-count block when no
    server tool ran (probed 2026-09-23), so that is the shape tested. [] after
    real searches is a quiet morning."""
    prov, calls, state = luna
    prov._create_checked = AsyncMock(return_value=_claude_reply(json.dumps(ROWS)))
    no_tools = {k: v for k, v in USAGE.items() if k != "server_tool_use_details"}

    async def chat_with(usage, text):
        async def fake(**kw):
            calls.append(kw)
            return openrouter.ChatResult(text=text, finish_reason="stop", usage=usage)
        return fake

    for text in ("[]", json.dumps(ROWS)):
        monkeypatch.setattr(openrouter, "chat", await chat_with(no_tools, text))
        out = await prov.search_web("q", None, label="web_search_general")
        assert len(out) == 1                                   # Claude's rows
        assert "(no search or page read ran)" in _messages()

    prov._create_checked.reset_mock()
    monkeypatch.setattr(openrouter, "chat", await chat_with(USAGE, "[]"))
    assert await prov.search_web("q", None, label="web_search_general") == []
    assert not prov._create_checked.await_count and not _messages()

    # A reply with NO usage object proves nothing either way (#692 review):
    # reading it as "no search" would send every scout to Claude as well on a
    # wire-shape change the breaker can't see. Its rows stand.
    monkeypatch.setattr(openrouter, "chat", await chat_with({}, json.dumps(ROWS)))
    assert len(await prov.search_web("q", None, label="web_search_general")) == 1
    assert not prov._create_checked.await_count and not _messages()


async def test_a_luna_scoring_reply_missing_an_id_reruns_on_claude(luna):
    """_parse_score_group scores an omitted item 0, and a 0 is DROPPED for good
    — so a Luna reply that leaves any id out re-runs the group on Claude."""
    prov, calls, state = luna
    state["script"] = lambda kw: json.dumps([{"item_id": "a", "relevance_score": 80}])
    prov._complete = AsyncMock(side_effect=lambda model, system, user, **kw: _scores_for(user))
    items = [ScoreInput(i, "T", f"https://e.example/{i}", "s", "Src") for i in ("a", "b")]
    results = await prov.score_items(items)
    assert {r.item_id: r.relevance_score for r in results} == {"a": 70, "b": 70}
    assert "(incomplete reply)" in _messages()


async def test_an_incomplete_luna_scoring_reply_logs_what_went_missing(luna, caplog):
    """One group a day fell back on "incomplete reply" alone (check-logs
    2026-10-09) — the log must name the missing ids AND any id the model
    returned that isn't in the group, or a mangled id and a skipped item
    look the same."""
    prov, calls, state = luna
    state["script"] = lambda kw: json.dumps([
        {"item_id": "a", "relevance_score": 80},
        {"item_id": "b-mangled", "relevance_score": 60},
    ])
    prov._complete = AsyncMock(side_effect=lambda model, system, user, **kw: _scores_for(user))
    items = [ScoreInput(i, f"Title {i}", f"https://e.example/{i}", "s", "Src")
             for i in ("a", "b", "c")]
    with caplog.at_level("WARNING", logger="ai_news.llm.provider"):
        await prov.score_items(items)
    (line,) = [r.getMessage() for r in caplog.records if "Luna reply for a" in r.getMessage()]
    assert "3-item group returned 2 row(s) (finish_reason=stop, " in line
    assert "missing 2 id(s)" in line and "#1 b 'Title b'" in line and "#2 c 'Title c'" in line
    assert "1 id(s) not in the group ['b-mangled']" in line


# Real (group id, id Luna returned) pairs from prod, 2026-10-24..30.
DRIFTED = [
    ("892ee288-5587-452b-b946-f3a565c552db", "892ee288-5587-452b-946f-3a565c552db"),
    ("39e86337-ac86-48fb-b40a-bcadcb0fc567", "39e86337-ac86-48fb-b40b-cadcb0fc567"),
    ("f4edf0d3-ed4f-464f-8d74-9038945af70b", "f4edf0d3-3f4d-464f-8d74-9038945af70b"),
    ("86ab17fe-dc8d-44c0-8cdc-31a3dc40badc", "86ab17fe-d8c0-44c0-8cdc-31a3dc40badc"),
]
OTHER_IDS = ["0345ebb1-34e4-4001-886b-ba2d2e78e0c6", "a4846dc8-3303-4ba7-b42c-2314c5e0168f"]
# Real pairs from prod, 2026-11-08 and 2026-11-13: both past the 4-edit limit
# (the last group rewritten, 7 edits; a whole group dropped, 5), both with the
# first group intact. Each sent its group to Sonnet.
DRIFTED_PAST_THE_EDIT_LIMIT = [
    ("ceb84521-142d-49cf-af05-201e4ead0751", "ceb84521-142d-49cf-af05-1e4ad7d10551"),
    ("a6f67cc3-4f1e-4f3f-a0da-63ed18b43be5", "a6f67cc3-4f3f-a0da-63ed18b43be5"),
]


async def test_a_luna_reply_with_one_garbled_id_is_repaired_not_rerun(luna, caplog):
    """10 of the 12 "incomplete reply" fallbacks of 2026-10-24..30 were one
    mis-transcribed UUID (check-logs 2026-10-30): the row is Luna's answer for
    that item, so it keeps its score instead of re-running the group on Claude."""
    prov, calls, state = luna
    real, garbled = DRIFTED[0]
    state["script"] = lambda kw: json.dumps([
        {"item_id": OTHER_IDS[0], "relevance_score": 80},
        {"item_id": garbled, "relevance_score": 55, "relevance_reason": "why"},
    ])
    prov._complete = AsyncMock(side_effect=lambda model, system, user, **kw: _scores_for(user))
    items = [ScoreInput(i, "T", f"https://e.example/{i}", "s", "Src") for i in (OTHER_IDS[0], real)]
    with caplog.at_level("INFO", logger="ai_news.llm.provider"):
        results = await prov.score_items(items)
    assert {r.item_id: r.relevance_score for r in results} == {OTHER_IDS[0]: 80, real: 55}
    assert not prov._complete.await_count and not _messages()
    assert any(f"repaired 1 drifted id(s) in a Luna reply [('{garbled}', '{real}')]"
               in r.getMessage() for r in caplog.records)


def test_only_an_unambiguous_garbled_id_is_repaired():
    from ai_news.llm.provider import _repair_drifted_ids

    want = {real for real, _ in DRIFTED} | set(OTHER_IDS)
    rows = [{"item_id": g} for _, g in DRIFTED] + [{"item_id": i} for i in OTHER_IDS]
    assert len(_repair_drifted_ids(rows, want)) == len(DRIFTED)
    assert {r["item_id"] for r in rows} == want

    # A stray that is no near-copy of anything (a skipped item plus an invented
    # id) is left alone, so the group still re-runs on Claude.
    rows = [{"item_id": "b-mangled"}]
    assert _repair_drifted_ids(rows, {"b"}) == [] and rows == [{"item_id": "b-mangled"}]
    # Two strays claiming the same id: neither is trusted.
    real, garbled = DRIFTED[0]
    rows = [{"item_id": garbled}, {"item_id": garbled[:-1] + "c"}]
    assert _repair_drifted_ids(rows, {real, OTHER_IDS[0]}) == []
    # A stray close to a missing id but also close to another group id is ambiguous.
    near_twin = real[:-2] + "ff"
    assert _repair_drifted_ids([{"item_id": garbled}], {real, near_twin}) == []
    # A stray near an id the reply DID return is not a stand-in for a missing one.
    assert _repair_drifted_ids([{"item_id": real}, {"item_id": garbled}],
                               {real, OTHER_IDS[0]}) == []
    # Two rows under the same garbled id: which one is the answer is unknowable.
    rows = [{"item_id": garbled, "relevance_score": 10},
            {"item_id": garbled, "relevance_score": 90}]
    assert _repair_drifted_ids(rows, {real}) == [] and {r["item_id"] for r in rows} == {garbled}


def test_a_stray_that_keeps_its_ids_first_group_is_repaired():
    """check-logs 2026-11-13: the week's two Luna fallbacks were one stray
    each, further than 4 edits from the missing id but opening with its first
    group. That group names the row; the other guards still bind."""
    from ai_news.llm.provider import _repair_drifted_ids

    want = {real for real, _ in DRIFTED_PAST_THE_EDIT_LIMIT} | set(OTHER_IDS)
    rows = ([{"item_id": g} for _, g in DRIFTED_PAST_THE_EDIT_LIMIT]
            + [{"item_id": i} for i in OTHER_IDS])
    assert sorted(_repair_drifted_ids(rows, want)) == sorted(
        (g, real) for real, g in DRIFTED_PAST_THE_EDIT_LIMIT)
    assert {r["item_id"] for r in rows} == want

    real, garbled = DRIFTED_PAST_THE_EDIT_LIMIT[0]
    # The id it opens as DID come back: the stray is not a stand-in for it.
    assert _repair_drifted_ids([{"item_id": real}, {"item_id": garbled}],
                               {real, OTHER_IDS[0]}) == []
    # Two group ids open the same way: ambiguous.
    twin = real[:9] + "0000-4000-8000-000000000000"
    assert _repair_drifted_ids([{"item_id": garbled}], {real, twin}) == []
    # Two strays opening as the same missing id: neither is trusted.
    rows = [{"item_id": garbled}, {"item_id": real[:9] + "ffff-4fff-8fff-ffffffffffff"}]
    assert _repair_drifted_ids(rows, {real, OTHER_IDS[0]}) == []


async def test_a_partly_repaired_luna_reply_still_reruns_on_claude(luna, caplog):
    """A repair never stands in for a skipped item: one garbled id is fixed,
    but a second id that simply isn't there still sends the group to Claude,
    and both lines are logged so the fallback is diagnosable."""
    prov, calls, state = luna
    real, garbled = DRIFTED[0]
    state["script"] = lambda kw: json.dumps([
        {"item_id": OTHER_IDS[0], "relevance_score": 80},
        {"item_id": garbled, "relevance_score": 55},
    ])
    prov._complete = AsyncMock(side_effect=lambda model, system, user, **kw: _scores_for(user))
    ids = (OTHER_IDS[0], real, OTHER_IDS[1])
    items = [ScoreInput(i, "T", f"https://e.example/{i}", "s", "Src") for i in ids]
    with caplog.at_level("INFO", logger="ai_news.llm.provider"):
        results = await prov.score_items(items)
    assert {r.item_id: r.relevance_score for r in results} == {i: 70 for i in ids}
    assert "(incomplete reply)" in _messages()
    msgs = [r.getMessage() for r in caplog.records]
    assert any("repaired 1 drifted id(s)" in m for m in msgs)
    (line,) = [m for m in msgs if "Luna reply for a" in m]
    assert f"missing 1 id(s) [\"#2 {OTHER_IDS[1]} 'T'\"]" in line


async def test_the_breaker_pauses_luna_after_a_bad_key_with_one_note(luna):
    prov, calls, state = luna
    state["script"] = lambda kw: openrouter.OpenRouterAccountError("HTTP 402")
    prov._create_checked = AsyncMock(return_value=_claude_reply(json.dumps(ROWS)))
    prov._complete = AsyncMock(side_effect=lambda model, system, user, **kw: _scores_for(user))

    assert len(await prov.search_web("q", None, label="a")) == 1
    assert len(calls) == 1 and prov._openrouter_paused()
    msgs = _messages()
    assert "OpenRouter paused for 30 min after 1 failure(s) in a row (HTTP 402)" in msgs
    # Paused: the next scout and the whole scoring pass skip Luna outright —
    # no call, no per-call note.
    assert len(await prov.search_web("q", None, label="b")) == 1
    items = [ScoreInput("a", "T", "https://e.example/a", "s", "Src")]
    assert (await prov.score_items(items))[0].relevance_score == 70
    assert len(calls) == 1 and not _messages()


async def test_the_breaker_trips_on_repeated_failures_but_never_on_refusals(luna, monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_BREAKER_FAILURES", 3)
    prov, calls, state = luna
    prov._create_checked = AsyncMock(return_value=_claude_reply(json.dumps(ROWS)))
    state["script"] = lambda kw: openrouter.OpenRouterRefusal("refused")
    for _ in range(4):
        await prov.search_web("q", None)
    assert not prov._openrouter_paused()                  # content, not the service
    state["script"] = lambda kw: openrouter.OpenRouterError("HTTP 503 after 3 attempts")
    for _ in range(3):
        await prov.search_web("q", None)
    assert prov._openrouter_paused()
    assert "after 3 failure(s) in a row" in _messages()


async def _fails(prov, n=1):
    for _ in range(n):
        with pytest.raises(openrouter.OpenRouterError):
            await prov._openrouter_chat(model=LUNA, system="s", messages=[])


async def test_the_breaker_needs_a_fresh_streak_after_its_pause(luna, monkeypatch):
    """After the cooldown it takes N NEW failures to trip again: the streak
    restarts at the trip, and calls in flight at the trip that fail during the
    pause don't count — so "in a row" never spans a pause. It used to re-trip
    on the first failure after the cooldown (LLM-9)."""
    import asyncio

    monkeypatch.setattr(config, "OPENROUTER_BREAKER_FAILURES", 3)
    prov, _calls, _state = luna
    gate, all_in, started = asyncio.Event(), asyncio.Event(), []

    async def failing_chat(**kw):
        started.append(1)
        if len(started) == 5:
            all_in.set()
        await gate.wait()
        raise openrouter.OpenRouterError("HTTP 503 after 3 attempts")

    monkeypatch.setattr(openrouter, "chat", failing_chat)
    tasks = [asyncio.create_task(_fails(prov)) for _ in range(5)]
    await all_in.wait()  # all five on the wire before any fails
    gate.set()
    await asyncio.gather(*tasks)
    assert prov._openrouter_paused()
    assert prov._openrouter_failures == 0  # the 4th and 5th landed while paused
    assert _messages().count("OpenRouter paused") == 1

    prov._openrouter_paused_until = 0.0  # the cooldown ran out
    await _fails(prov, 2)
    assert not prov._openrouter_paused()  # two is not yet a streak of three
    await _fails(prov)
    assert prov._openrouter_paused()
    assert "after 3 failure(s) in a row" in _messages()


async def test_each_run_starts_with_the_breaker_closed(luna):
    """The provider is a process singleton: in the ops-panel process a trip
    from an earlier run carried into the next one silently (LLM-9).
    ``run_daily`` resets it (see ``test_run_daily_resets_the_providers_run_state``)."""
    prov, _calls, state = luna
    state["script"] = lambda kw: openrouter.OpenRouterAccountError("HTTP 402")
    await _fails(prov)
    assert prov._openrouter_paused()
    drain_anomalies()

    prov.reset_run_state()
    assert not prov._openrouter_paused() and prov._openrouter_failures == 0


async def test_run_daily_resets_the_providers_run_state(session, monkeypatch):
    """Every run — the timers' and the ops panel's in-process ones alike —
    goes through ``_run_with_session``, which resets the provider before any
    stage runs (LLM-9)."""
    from ai_news.llm.provider import StubProvider
    from ai_news.pipeline import run as run_mod

    order: list[str] = []

    class _Spy(StubProvider):
        def reset_run_state(self):
            order.append("reset")

    async def stages(*_a, **_k):
        order.append("stages")
        return "summary"

    monkeypatch.setattr(run_mod, "_run_stages", stages)
    assert await run_mod.run_daily(session, provider=_Spy(), dry_run=True) == "summary"
    assert order == ["reset", "stages"]


async def test_a_caller_can_ask_for_one_attempt_only(key):
    transport, seen = _transport((500, {"error": {"message": "down"}}), (200, _ok("late")))
    with pytest.raises(openrouter.OpenRouterError, match="after 1 attempts"):
        await openrouter.chat(model=LUNA, system="s", messages=[], effort="low", max_tokens=9, timeout=5,
                              retries=0, transport=transport)
    assert len(seen) == 1
