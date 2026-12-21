"""Install the model and its API profiles through the local oMLX admin API."""

import base64
import json
import time
import zlib
from urllib.parse import quote

from runtime import ALIAS, DRAFT, MODEL, PROFILES


ADMIN = "/admin/api"
MODEL_ID = MODEL.split("/")[1]
LOCAL_BUILD = "AEON4-35B-A3B-LIBERATED-MLX-4bit-Tuned"


def defaults(context):
    return dict(max_context_window=context, temperature=1.0, top_p=0.95, top_k=20,
                force_sampling=False, thinking_budget_enabled=False)


def recipe(profile, context):
    settings = defaults(context) | profile.settings()
    payload = json.dumps(settings, separators=(",", ":"), sort_keys=True).encode()
    return "omlx-recipe:1:" + base64.urlsafe_b64encode(zlib.compress(payload, 9)).rstrip(b"=").decode()


def _download(api, repo):
    def tasks():
        return api.json(f"{ADMIN}/hf/tasks")["tasks"]

    task = next((t for t in tasks() if t["repo_id"] == repo and t["status"] in {"pending", "downloading"}), None)
    if task is None:
        task = api.json(f"{ADMIN}/hf/download", {"repo_id": repo})["task"]
    print(f"Downloading {repo} in oMLX. You can resume setup after an interruption.", flush=True)
    last = -1
    while task["status"] in {"pending", "downloading"}:
        percent = int(task["progress"])
        if percent != last:
            print(f"{percent}%", flush=True)
            last = percent
        time.sleep(2)
        task = next((t for t in tasks() if t["task_id"] == task["task_id"]), None)
        if task is None:
            raise RuntimeError("Download disappeared. Check the oMLX download queue.")
    if task["status"] != "completed":
        raise RuntimeError(f"{repo}: {task['status']} {task.get('error', '')}")


def _model(api):
    rows = api.json(f"{ADMIN}/models")["models"]
    owner = next((r for r in rows if (r.get("settings") or {}).get("model_alias") == ALIAS or r["id"] == ALIAS), None)
    if owner:
        if owner["id"] not in (MODEL_ID, LOCAL_BUILD):
            raise RuntimeError(f"Another model owns {ALIAS}. No changes made.")
        return owner
    return next((r for r in rows if r["id"] == MODEL_ID), None)


def _splash(model):
    return next((e for e in model["external_engines"] if e["id"] == "splash"), {})


def _install(api, repo):
    _download(api, repo)
    # The downloader marks completion just before the model-pool refresh.
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        model = _model(api)
        if model and (repo == MODEL or not _splash(model).get("draft_repo")):
            return model
        time.sleep(1)
    raise RuntimeError(f"oMLX has not discovered {repo}. Restart oMLX and rerun setup-omlx.")


def setup(api, context):
    config = api.json(f"{ADMIN}/global-settings")
    if not config["external_engines"]["splash"]["available"]:
        raise RuntimeError("Install Splash and check oMLX Settings > Integrations > Splash before continuing.")
    integration = config["integrations"]
    if integration["splash_kv_format"] != "int8" or integration["splash_activations"] != "bf16":
        print("Your global Splash settings differ from INT8 KV / BF16 activations. Leaving them unchanged.")
    model = _model(api) or _install(api, MODEL)
    if _splash(model).get("draft_repo") == DRAFT:
        model = _install(api, DRAFT)
    engine = _splash(model)
    if not engine.get("compatible"):
        raise RuntimeError(engine.get("reason") or "oMLX cannot run this model with Splash.")

    path = f"{ADMIN}/models/{quote(model['id'], safe='')}"
    current = model.get("settings") or {}
    if current.get("model_alias") not in (None, "", ALIAS):
        raise RuntimeError("This checkpoint already has a different alias. No settings changed.")
    saved = api.json(f"{path}/profiles")["profiles"]
    missing = []
    for profile in PROFILES.values():
        if not profile.name:
            continue
        name = profile.name
        existing = next((p for p in saved if p["name"] == name or p.get("api_name") == name), None)
        if not existing:
            missing.append(profile)
        elif not (existing["expose_as_model"] and existing.get("api_name") == name
                  and existing["settings"] == profile.settings()):
            raise RuntimeError(f"Existing profile {name!r} differs. Rename it in oMLX before setup.")

    settings = dict(defaults(context), model_alias=ALIAS, external_engine="splash", dflash_enabled=False)
    changed = {k: v for k, v in settings.items() if current.get(k) != v}
    if changed:
        if model["loaded"] or model["is_loading"]:
            raise RuntimeError("Unload this model in oMLX before changing its settings.")
        api.json(f"{path}/settings", changed, method="PUT")
    for profile in missing:
        api.json(f"{path}/profiles", dict(name=profile.name, api_name=profile.name,
                 display_name=profile.name.capitalize(), expose_as_model=True, settings=profile.settings()))
    ids = {row["id"] for row in api.json("/v1/models")["data"]}
    expected = [p.model for p in PROFILES.values()]
    if not ids.issuperset(expected):
        raise RuntimeError(f"oMLX did not expose: {', '.join(sorted(set(expected) - ids))}")
    print("Ready in oMLX:", ", ".join(expected))
