"""Claude client (Anthropic SDK) with per-call usage accounting.

Works against the Anthropic API directly (ANTHROPIC_API_KEY) or through
OpenRouter's Anthropic-compatible endpoint (OPENROUTER_API_KEY). Every call is
appended to a JSONL usage log so the usage report can be rebuilt from the run.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any

import anthropic

from .config import PRICES, Settings


class LLMClient:
    def __init__(self, settings: Settings, usage_path: str):
        if not settings.api_key:
            raise RuntimeError("No API key: set OPENROUTER_API_KEY (or ANTHROPIC_API_KEY) in .env")
        base_url = settings.base_url or "https://api.anthropic.com"
        if settings.provider == "openrouter":
            self.client = anthropic.Anthropic(base_url=base_url, auth_token=settings.api_key, api_key=None,
                                              max_retries=5, timeout=300)
        else:
            self.client = anthropic.Anthropic(base_url=base_url, api_key=settings.api_key, max_retries=5, timeout=300)
        self.settings = settings
        self.usage_path = usage_path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(usage_path), exist_ok=True)

    def create(self, *, model: str, purpose: str, case_id: str | None = None, **kwargs: Any) -> Any:
        started = time.time()
        resp = self.client.messages.create(model=self.settings.wire_model(model), **kwargs)
        u = resp.usage
        rec = {
            "ts": round(started, 3),
            "seconds": round(time.time() - started, 2),
            "model": model,
            "provider": self.settings.provider,
            "purpose": purpose,
            "case_id": case_id,
            "input_tokens": u.input_tokens or 0,
            "output_tokens": u.output_tokens or 0,
            "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
            "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
            "stop_reason": resp.stop_reason,
        }
        rec["cost_usd"] = round(cost_of(rec), 6)
        billed = getattr(u, "cost", None)  # OpenRouter reports the amount actually charged
        if billed is not None:
            rec["billed_cost_usd"] = billed
        with self._lock, open(self.usage_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        return resp


def cost_of(rec: dict[str, Any]) -> float:
    p_in, p_out, p_cr, p_cw = PRICES.get(rec["model"], PRICES["claude-haiku-5-5"])
    return (
        rec["input_tokens"] * p_in
        + rec["output_tokens"] * p_out
        + rec.get("cache_read_input_tokens", 0) * p_cr
        + rec.get("cache_creation_input_tokens", 0) * p_cw
    ) / 1e6


def text_of(resp: Any) -> str:
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


def parse_json(text: str) -> Any:
    """Parse the first JSON object/array in a model reply (tolerates code fences)."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        i, j = t.find(opener), t.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(t[i : j + 1])
            except json.JSONDecodeError:
                continue
    return json.loads(t)
