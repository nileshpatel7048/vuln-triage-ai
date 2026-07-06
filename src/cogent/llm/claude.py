"""Thin Claude wrapper.

Isolates the anthropic SDK so the rest of the code depends on one small surface.
Degrades gracefully: if no API key is configured, `available` is False and callers
fall back to heuristic paths (retrieval and eval never require the LLM).
"""
from __future__ import annotations

import json
import re

from ..config import get_settings


class LLMUnavailable(RuntimeError):
    pass


class ClaudeClient:
    def __init__(self):
        self.settings = get_settings()
        self._client = None

    @property
    def available(self) -> bool:
        return self.settings.has_llm

    def _get(self):
        if not self.available:
            raise LLMUnavailable(
                "ANTHROPIC_API_KEY not set — LLM-backed steps are disabled. "
                "Retrieval and evaluation still work; add the key to .env to enable "
                "reranking justification and grounded generation."
            )
        if self._client is None:
            from anthropic import Anthropic

            self._client = Anthropic()
        return self._client

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        client = self._get()
        resp = client.messages.create(
            model=self.settings.model,
            max_tokens=max_tokens or self.settings.llm_max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in resp.content if block.type == "text")

    def complete_json(self, system: str, user: str, max_tokens: int | None = None):
        """Complete and parse a JSON object/array from the response."""
        raw = self.complete(system + "\n\nRespond with valid JSON only.", user, max_tokens)
        return _extract_json(raw)


def _extract_json(text: str):
    text = text.strip()
    # strip ```json fences if present
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # salvage the first {...} or [...] block
        for opener, closer in (("[", "]"), ("{", "}")):
            i, j = text.find(opener), text.rfind(closer)
            if i != -1 and j != -1 and j > i:
                try:
                    return json.loads(text[i : j + 1])
                except json.JSONDecodeError:
                    continue
        raise
