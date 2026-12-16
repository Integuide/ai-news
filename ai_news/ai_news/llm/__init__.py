"""LLM layer — the scoring + assembly brains of the pipeline.

``get_provider()`` returns a live ``ClaudeProvider`` when an Anthropic key is
configured, otherwise a deterministic ``StubProvider``. At runtime the pipeline
requires a key (``config.require_llm``), so the stub is reached only by the test
suite and as the assembly safety-net. Both honour the same interface.
"""

from ai_news.llm.provider import (
    AssembleResult,
    AssembledItem,
    LLMProvider,
    ScoreInput,
    ScoreResult,
    get_provider,
    reset_provider,
)

__all__ = [
    "AssembleResult",
    "AssembledItem",
    "LLMProvider",
    "ScoreInput",
    "ScoreResult",
    "get_provider",
    "reset_provider",
]
