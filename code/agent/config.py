"""Runtime configuration. Secrets come from the environment / a local .env only."""

from __future__ import annotations

import os
from dataclasses import dataclass

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(CODE_DIR)


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # optional dependency
        return
    for path in (os.path.join(REPO_DIR, ".env"), os.path.join(CODE_DIR, ".env")):
        if os.path.exists(path):
            load_dotenv(path, override=False)


_load_dotenv()

# USD per million tokens: (input, output, cache_read, cache_write). Source: provider price lists, Dec 2026.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
}


@dataclass(frozen=True)
class Settings:
    provider: str
    base_url: str | None
    api_key: str | None
    planner_model: str
    vision_model: str
    judge_model: str
    dataset_dir: str
    cache_dir: str
    traces_dir: str
    workers: int

    def wire_model(self, model: str) -> str:
        """Model id as the provider expects it (OpenRouter prefixes the vendor)."""
        if self.provider == "openrouter":
            return "anthropic/" + model.replace("claude-haiku-5-5", "claude-haiku-5.5").replace(
                "claude-sonnet-5-5", "claude-sonnet-5.5").replace("claude-opus-5-5", "claude-opus-5.5")
        return model


def load_settings() -> Settings:
    if os.environ.get("ANTHROPIC_API_KEY"):
        provider, base_url, key = "anthropic", None, os.environ["ANTHROPIC_API_KEY"]
    else:
        provider = "openrouter"
        base_url = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api")
        key = os.environ.get("OPENROUTER_API_KEY")
    return Settings(
        provider=provider,
        base_url=base_url,
        api_key=key,
        planner_model=os.environ.get("PLANNER_MODEL", "claude-haiku-5-5"),
        vision_model=os.environ.get("VISION_MODEL", "claude-haiku-5-5"),
        judge_model=os.environ.get("JUDGE_MODEL", "claude-haiku-5-5"),
        dataset_dir=os.environ.get("DATASET_DIR", os.path.join(REPO_DIR, "dataset")),
        cache_dir=os.environ.get("CACHE_DIR", os.path.join(CODE_DIR, "cache")),
        traces_dir=os.environ.get("TRACES_DIR", os.path.join(CODE_DIR, "traces")),
        workers=int(os.environ.get("WORKERS", "8")),
    )
