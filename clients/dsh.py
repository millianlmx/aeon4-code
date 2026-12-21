"""Run DeepSeek Harness with a private home and a local Chat Completions route."""

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def session(*, base_url: str, api_key: str, model: str, context: int, args: list[str]):
    if not args:
        args = ["web", "--port", "0"]
    elif args[0] not in ("web", "headless"):
        args = ["headless", *args]

    provider = {
        "api": "openai-completions",
        "baseURL": base_url,
        "apiKeyEnv": "AEON4_DSH_API_KEY",
        "models": [{"id": model, "contextWindow": context}],
        "compat": {
            "maxTokensField": "max_tokens",
            "supportsStore": False,
            "supportsStrictMode": False,
        },
    }
    patch = [
        {"id": "llm-pi-ai", "config": {"providers": {"aeon4": provider}}},
        {"id": "agent-default-model", "config": {"provider": "aeon4", "model": model}},
        {"id": "llm-deepseek", "disabled": True},
        {"id": "llm-deepseek-account", "disabled": True},
        {"id": "session-log-deepseek", "config": {"enabled": False}},
        {"id": "session-title-llm", "disabled": True},
    ]
    with tempfile.TemporaryDirectory(prefix="aeon4-dsh-") as home:
        # Both shipped profiles read this YAML overlay. JSON keeps model IDs literal.
        Path(home, "cordis.patch.yml").write_text(json.dumps(patch), encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not k.startswith("DSH_")}
        env.update(DSH_HOME=home, DSH_TELEMETRY_DISABLED="1", AEON4_DSH_API_KEY=api_key)
        yield ["dsh", *args], env
