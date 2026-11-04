"""The Anthropic client and the one kind of request the analysis step makes."""

from __future__ import annotations

import os
from typing import Any

from loguru import logger

# Models that can decline a request with stop_reason "refusal" and accept server-side fallbacks.
_FALLBACK_MODELS = {"claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_TOKENS = 16000


class AnalysisRefused(Exception):
    pass


def get_client() -> Any | None:
    """The API client, or None (with a log message) if analysis is not configured."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        logger.info("Analysis skipped: ANTHROPIC_API_KEY is not set")
        return None
    try:
        import anthropic
    except ImportError:
        logger.info("Analysis skipped: install the extra with pip install 'paper-analyzer[analysis]'")
        return None
    return anthropic.Anthropic()


def ask(client: Any, model: str, system: str, content: list[dict]) -> str:
    """Send one user message and return the text of the reply. Streams, as inputs can be long."""
    options: dict[str, Any] = {}
    if model in _FALLBACK_MODELS:
        options = {"betas": [_FALLBACK_BETA], "fallbacks": "default"}
    with client.beta.messages.stream(
        model=model,
        max_tokens=MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": content}],
        **options,
    ) as stream:
        response = stream.get_final_message()
    if response.stop_reason == "refusal":
        raise AnalysisRefused(f"{model} declined the request")
    return "".join(block.text for block in response.content if block.type == "text").strip()
