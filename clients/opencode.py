import json
import os
import tempfile
from contextlib import contextmanager


@contextmanager
def session(*, base_url: str, api_key: str, model: str, context: int, args: list[str]):
    config = {
        "model": f"aeon4/{model}",
        "update": "disable",
        "policies": [
            {"action": "provider.use", "resource": "*", "effect": "deny"},
            {"action": "provider.use", "resource": "aeon4", "effect": "allow"},
        ],
        "providers": {
            "aeon4": {
                "package": "@opencode/ai/providers/openai-compatible",
                "env": ["AEON4_LOCAL_KEY"],
                "settings": {"baseURL": base_url},
                "compatibility": {"maxTokensField": "max_tokens"},
                "body": {"temperature": 0} if ":" in model else {},
                "models": {
                    model: {
                        "capabilities": {"tools": True, "input": ["text"]},
                        "limit": {"context": context},
                    }
                },
            }
        },
    }
    # The shared server has its own environment. Keep this server's config and DB private.
    with tempfile.TemporaryDirectory(prefix="aeon4-opencode-") as root:
        env = {k: v for k, v in os.environ.items() if not k.startswith("OPENCODE_")}
        for area in ("config", "data", "state", "cache"):
            env[f"XDG_{area.upper()}_HOME"] = os.path.join(root, area)
        env.update(
            AEON4_LOCAL_KEY=api_key,
            OPENCODE_CONFIG_CONTENT=json.dumps(config),
            OPENCODE_DISABLE_PROJECT_CONFIG="1",
            OPENCODE_DISABLE_MODELS_FETCH="1",
        )
        yield ["opencode", "--standalone", *args], env
