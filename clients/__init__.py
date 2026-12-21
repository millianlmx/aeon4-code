import secrets
import subprocess
import tempfile
from pathlib import Path

from . import dsh, omp, opencode

CLIENTS = {"opencode": opencode.session, "omp": omp.session, "dsh": dsh.session}
INSTALL = {
    "opencode": "npm install -g @opencode/cli@2.6.6",
    "omp": "brew install can1357/tap/omp",
    "dsh": "npm install -g @deepseek-ai/dsh@0.3.0-rc.4",
}
_TEST_ARGS = {
    "opencode": ["run", "--title", "AEON4 check"],
    "omp": ["-p", "--no-tools", "--tools", "read"],
    "dsh": ["headless", "--permission-mode", "read-only"],
}


def run(name, api, model, context, args, *, test_dir=None):
    with CLIENTS[name](base_url=api.base_url, api_key=api.key or "local",
                       model=model, context=context, args=args) as (command, env):
        for key in ("HF_TOKEN", "OMLX_API_KEY", "SPLASH_API_KEY", "OPENAI_API_KEY",
                    "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY", "GITHUB_TOKEN", "GH_TOKEN"):
            env.pop(key, None)
        if test_dir is None:
            return subprocess.run(command, env=env).returncode
        return subprocess.run(command, env=env, cwd=test_dir, timeout=180, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")


def test_clients(names, api, model, context):
    prompt = ("Use your file-reading tool to read badge.py in this directory. Do not execute code or edit files. "
              "What exact string does badge('ok') return? Reply with only that string, without quotes.")
    failures = []
    for name in names:
        print(f"Testing {name} with a new temporary project...", flush=True)
        suffix = secrets.token_hex(4)
        with tempfile.TemporaryDirectory(prefix="aeon4-check-") as work:
            Path(work, "badge.py").write_text(f"def badge(value):\n    return 'AEON-' + value + '-{suffix}'\n")
            try:
                result = run(name, api, model, context, [*_TEST_ARGS[name], prompt], test_dir=work)
            except subprocess.TimeoutExpired:
                print(f"FAIL  {name}: timeout after 180 seconds")
                failures.append(name)
                continue
        if result.returncode or f"AEON-ok-{suffix}" not in result.stdout:
            failures.append(name)
            output = result.stdout[-800:]
            if api.key:
                output = output.replace(api.key, "[redacted]")
            print(f"FAIL  {name}: exit {result.returncode} · {output!r}", flush=True)
        else:
            print(f"PASS  {name}: read badge.py and computed the expected string", flush=True)
    return int(bool(failures))
