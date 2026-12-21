import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def session(*, base_url: str, api_key: str, model: str, context: int, args: list[str]):
    # Register the literal ID so OMP doesn't parse :fast or :low as a CLI modifier.
    selector = f"aeon4/{model}"
    compat = {
        "maxTokensField": "max_tokens",
        "supportsStore": False,
        "supportsReasoningEffort": False,
    }
    if ":" in model:
        compat["extraBody"] = {"temperature": 0}
    provider = {
        "api": "openai-completions",
        "baseUrl": base_url,
        "apiKey": "AEON4_OMP_API_KEY",
        "authHeader": True,
        "models": [{"id": model, "contextWindow": context, "reasoning": False, "compat": compat}],
    }

    with TemporaryDirectory(prefix="aeon4-omp-") as home:
        agent = Path(home) / ".omp" / "agent"
        agent.mkdir(parents=True)
        models = json.dumps({"providers": {"aeon4": provider}})
        (agent / "models.yml").write_text(models, encoding="utf-8")
        # Override project-level model saves so even picker changes stay temporary.
        overlay = agent / "overlay.yml"
        overlay.write_text("modelRoleStorage: global\n", encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OMP_", "PI_", "XDG_"))}
        env.update(
            HOME=home,
            OMP_PROFILE="default",
            OMP_SKIP_SETUP="1",
            PI_CODING_AGENT_DIR=str(agent),
            PI_CONFIG_FILES=str(overlay),
            AEON4_OMP_API_KEY=api_key,
        )
        command = [
            "omp", "--model", selector, "--models", selector,
            "--offline", "--no-session", "--no-title", *args,
        ]
        yield command, env
