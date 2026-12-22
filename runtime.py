"""One local endpoint per session. Only the server this process starts is stopped."""

import http.client
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


MODEL = "Millian/AEON4-Code-35B-A3B-MLX-4bit"
REVISION = "e80aac54bfaf573517026a9da42fa10e8bdbdb11"
DRAFT = "incoai/Qwen4-35B-A3B-DFlash2"
DRAFT_REVISION = "c5a9152602aa9af9165e518f1df3aa09688217fe"
AGENT_DRAFT = "dari-ai/Qwen4-35B-A3B-DFlash2-Agent"
AGENT_REVISION = "3c4b6387b3e90fd0bf0cf4b1fbb0a6ae4d26d8f9"
ALIAS = "AEON4-Code"
CONTEXT = 262144
HOST = "127.0.0.1"


@dataclass(frozen=True)
class Profile:
    name: str
    effort: str
    temperature: float
    budget: int = 0

    @property
    def model(self):
        return f"{ALIAS}:{self.name}" if self.name else ALIAS

    def settings(self):
        settings = {"temperature": self.temperature, "chat_template_kwargs": {"reasoning_effort": self.effort}}
        if self.budget:
            settings.update(thinking_budget_enabled=True, thinking_budget_tokens=self.budget)
        elif self.effort == "low":
            settings["thinking_budget_enabled"] = False
        return settings


PROFILES = {
    "fast": Profile("fast", "none", 0.0),
    "limited": Profile("limited", "low", 0.0, 96),
    "low": Profile("low", "low", 0.0),
    "high": Profile("", "high", 1.0),
}


class Endpoint:
    def __init__(self, port, key):
        if not 1 <= port <= 65535:
            raise ValueError("Invalid local port")
        self.port = port
        self.key = key
        self.base_url = f"http://{HOST}:{port}/v1"

    @contextmanager
    def request(self, path, body=None, method=None):
        # Never route a local bearer token through a proxy or follow a redirect.
        conn = http.client.HTTPConnection(HOST, self.port, timeout=1800)
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        try:
            data = None if body is None else json.dumps(body).encode()
            conn.request(method or ("GET" if data is None else "POST"), path, data, headers)
            response = conn.getresponse()
            if not 200 <= response.status < 300:
                detail = response.read(800).decode(errors="replace")
                raise RuntimeError(f"{path}: HTTP {response.status} {detail}")
            yield response
        finally:
            conn.close()

    def json(self, path, body=None, method=None):
        with self.request(path, body, method) as response:
            return json.load(response)

    def context(self, model, requested):
        rows = self.json("/v1/models")["data"]
        row = next((r for r in rows if r["id"] == model), None)
        if not row:
            raise RuntimeError(f"{model} not served at {self.base_url}. Check the profile or run aeon4 setup-omlx for oMLX.")
        limit = row.get("max_model_len") or row.get("context_length") or row.get("max_context_tokens")
        return min(requested, limit) if limit else requested


def omlx_endpoint():
    path = Path.home() / ".omlx/settings.json"
    config = json.loads(path.read_text()) if path.is_file() else {}
    configured = config.get("server", {}).get("port", 8000)
    port = int(os.getenv("OMLX_PORT", configured))
    default_key = config.get("auth", {}).get("api_key") if port == configured else None
    return Endpoint(port, os.getenv("OMLX_API_KEY", default_key))


def splash_sources(model_dir, draft_dir, agent_draft):
    if model_dir:
        if not draft_dir:
            raise ValueError("--model-dir requires --draft-dir for an offline pair")
        model_dir = model_dir.expanduser().resolve(strict=True)
        if not (model_dir / "model.safetensors.index.json").is_file():
            raise ValueError(f"{model_dir}: expected the local AEON4 MLX model directory")
        args = ["--model-dir", str(model_dir)]
    else:
        args = ["--revision", REVISION]
    if draft_dir:
        from draft.checkpoint import read_config

        draft_dir = draft_dir.expanduser().resolve(strict=True)
        read_config(draft_dir)
        return args + ["--draft-model", str(draft_dir)]
    draft, revision = (AGENT_DRAFT, AGENT_REVISION) if agent_draft else (DRAFT, DRAFT_REVISION)
    return args + ["--draft-model", draft, "--draft-revision", revision]


def splash_command(profile, context, port, sources):
    binary = shutil.which("splash")
    if not binary:
        raise RuntimeError("Install Splash: brew install incoai/tap/splash")
    command = [binary, "serve", "--model", MODEL, *sources,
               "--host", HOST, "--port", str(port), "--no-webui",
               "--max-context", str(context), "--kv-format", "int8", "--activations", "bf16",
               "--served-model-name", profile.model, "--announce-served-name",
               "--reasoning-effort", profile.effort, "--sampling-default", f"temperature={profile.temperature}",
               "--sampling-default", "top_p=0.95", "--sampling-default", "top_k=20"]
    if profile.budget:
        command.extend(["--thinking-token-budget", str(profile.budget)])
    return command


def splash_env(key):
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if key:
        env["SPLASH_API_KEY"] = key
    else:
        env.pop("SPLASH_API_KEY", None)
    for name in ("PYTHONHOME", "PYTHONPATH", "SPLASH_THINKING_TOKEN_BUDGET", "OMLX_API_KEY"):
        env.pop(name, None)
    return env


def _drain(stream):
    for _ in stream:
        pass


@contextmanager
def private_server(profile, context, sources):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    key = secrets.token_urlsafe(32)
    command = splash_command(profile, context, port, sources)
    notice = "" if "--model-dir" in sources else " First use downloads about 35 GB from Hugging Face."
    print(f"Starting {profile.model}.{notice}", file=sys.stderr)
    proc = subprocess.Popen(command, env=splash_env(key), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True, text=True, errors="replace")
    try:
        for line in proc.stdout:
            if "Decode step costs" in line or ("Warming up ·" in line and "· 0 of" not in line):
                continue
            print(line, file=sys.stderr, end="", flush=True)
            if "Ready ·" in line:
                break
        else:
            raise RuntimeError(f"Splash exited before becoming ready (exit {proc.wait()}).")
        # Avoid interleaving request logs with a terminal client's screen.
        reader = threading.Thread(target=_drain, args=(proc.stdout,), daemon=True)
        reader.start()
        yield Endpoint(port, key)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=35)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        proc.stdout.close()
