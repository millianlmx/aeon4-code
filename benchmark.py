"""Local coding checks. Never execute a model's answer."""

import json
from pathlib import Path
import sysconfig
import time


CHAT = "/v1/chat/completions"
QUESTIONS = {
    "python": "Write a complete Python implementation of a red-black tree with insert, delete and search, plus unit tests.",
    "typescript": "Implement in TypeScript a typed event emitter with wildcard subscriptions, once(), and async iteration, with tests using vitest.",
    "rust": "Write a Rust CLI that recursively finds duplicate files by size then BLAKE3 hash, using rayon, with clap argument parsing.",
    "patch": "Review and replace this cache with a bounded, per-key single-flight TTL cache. Include cancellation-safe asyncio code and tests demonstrating the old race and the fix.\nasync def get(k):\n    if k not in cache: cache[k] = await load(k)\n    return cache[k]",
    "sql": "Design a PostgreSQL migration for a live multi-tenant issue tracker. Replace integer issue IDs with tenant-scoped IDs, maintain foreign keys and handle concurrent writers. Give reversible SQL and explain locking.",
    "go": "Write Go code and tests for a streaming UTF-8 CSV parser with quoted multiline fields, escaped quotes, CRLF, and errors with exact row and column. Do not use encoding/csv.",
}


def _json_answer(text):
    # Score the first answer only, including when a Markdown heading precedes the array.
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "```")):
            continue
        try:
            return json.loads(line)
        except ValueError:
            return None
    return None


def check(api, model):
    tool = {"type": "function", "function": {
        "name": "read_file", "description": "Read a project's JSON file by relative path.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    }}
    messages = [
        {"role": "system", "content": (
            "You are a JSON Patch editor. After reading the file, emit a JSON array only, without prose or Markdown. "
            "In JSON Pointer segments, encode ~ as ~0 and / as ~1, in that order."
        )},
        {"role": "user", "content": (
            "Use read_file exactly once to read routes.json. Then return a JSON Patch array (RFC 6902). "
            "In order: replace the timeout of route b with 0, remove flag a/b~c, append the string canary "
            "to route b's tags using the append token. Use replace, remove and add with no extra keys."
        )},
    ]
    body = dict(model=model, messages=messages, tools=[tool], max_tokens=4096, stream=False)
    reply = api.json(CHAT, body)["choices"][0]["message"]
    calls = reply.get("tool_calls") or []
    if len(calls) != 1 or calls[0]["function"]["name"] != "read_file":
        raise RuntimeError("Expected one read_file tool call. Check the chat template and profile.")
    call = calls[0]
    if json.loads(call["function"]["arguments"]) != {"path": "routes.json"}:
        raise RuntimeError("The tool call did not request routes.json.")
    print("PASS  read_file(routes.json)", flush=True)
    fixture = {"routes": [{"id": "a"}, {"id": "b", "timeout": 30, "tags": ["blue"]}], "flags": {"a/b~c": True}}
    messages.extend([reply, {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(fixture)}])
    result = api.json(CHAT, body)["choices"][0]
    text = (result["message"].get("content") or "").strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2][:-3]
    expected = [
        {"op": "replace", "path": "/routes/1/timeout", "value": 0},
        {"op": "remove", "path": "/flags/a~1b~0c"},
        {"op": "add", "path": "/routes/1/tags/-", "value": "canary"},
    ]
    if result["finish_reason"] != "stop" or not text:
        raise RuntimeError(f"No complete patch (finish: {result['finish_reason']}). Try the fast profile.")
    try:
        patch = json.loads(text)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Expected a JSON Patch array, got invalid JSON at character {error.pos}.") from None
    if json.dumps(patch, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise RuntimeError(f"Incorrect JSON Patch: {text[:500]!r}")
    print("PASS  JSON Patch: array index, escaped key, append token")


def _messages(prompt):
    return [{"role": "user", "content": prompt}]


def _long_prompts(api, model, target, omlx):
    # Count with the server tokenizer. Messages and Chat can have different template overhead.
    route = "/v1/messages/count_tokens" if omlx else CHAT + "/count_tokens"

    def count(text):
        return api.json(route, dict(model=model, messages=_messages(text)))["input_tokens"]

    probe = "# file: probe.py\nprint(7)"
    usage = api.json(CHAT, dict(model=model, messages=_messages(probe), max_tokens=1))["usage"]
    overhead = usage["prompt_tokens"] - count(probe)
    chunks = []
    size = 0
    for path in sorted(Path(sysconfig.get_path("stdlib")).glob("[a-z]*.py")):
        chunk = f"\n# file: {path.name}\n" + path.read_text(encoding="utf-8")
        chunks.append(chunk)
        size += len(chunk)
        if size > target * 5:
            break
    code = "".join(chunks)
    marks = [(0.2, "east", 7139), (1.65, "north", 2801), (2.95, "west", 9463)]
    for pos, name, value in reversed(marks):
        cut = code.find("\n", int(target * pos))
        if cut < 0:
            raise RuntimeError("Not enough Python standard library source for the benchmark.")
        code = code[:cut] + f"\n# file: shard_{name}.py\nSHARD_{name.upper()} = {value}\n" + code[cut:]

    end = min(len(code), int(target * 3.6))
    for _ in range(8):
        prefix = code[:end] + "\n# end"
        n = count(prefix) + overhead
        if 160 <= target - n <= 512:
            break
        end = min(len(code), int(end * (target - 256) / n))
    else:
        raise RuntimeError("Could not size the benchmark prefix with the server tokenizer.")
    if not all(f"SHARD_{name.upper()} = {v}" in prefix for _, name, v in marks):
        raise RuntimeError("A retrieval marker did not fit in the requested prompt.")
    instruction = ("\n\nEnd of reference files. Find SHARD_EAST, SHARD_NORTH and SHARD_WEST in the three shard files. "
                   "Start your answer with a single JSON array containing their three integer values in that order. "
                   "Then complete this separate task: ")
    base = count(" x")
    for name, question in QUESTIONS.items():
        tail = instruction + question
        pad = target - n - (count(" x" + tail) - base)
        if pad < 1:
            raise RuntimeError("Not enough room for the coding prompt.")
        yield name, prefix + " x" * pad + tail


def _sample(api, model, prompt, tokens):
    body = dict(model=model, messages=_messages(prompt), max_tokens=tokens,
                stream=True, stream_options={"include_usage": True})
    first = usage = finish = None
    metrics, timings, visible = {}, {}, []
    start = time.perf_counter()
    with api.request(CHAT, body) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            metrics = event.get("metrics") or metrics
            timings = event.get("timings") or timings
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                if first is None and (delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")):
                    first = time.perf_counter()
                if delta.get("content"):
                    visible.append(delta["content"])
        else:
            raise RuntimeError("Truncated response stream")
    stop = time.perf_counter()
    if first is None or not usage or finish not in {"length", "stop"}:
        raise RuntimeError("Incomplete generation or missing token usage")
    rate = timings.get("predicted_per_second") or usage.get("generation_tokens_per_second")
    seconds = metrics.get("request_latency", {}).get("first_token_to_done_ms", 0) / 1000
    decoded = metrics.get("decode", {}).get("tokens")
    if not seconds or not decoded:
        decoded = usage["completion_tokens"] if rate else usage["completion_tokens"] - 1
        seconds = decoded / rate if rate else stop - first
    if seconds <= 0 or decoded < 1:
        raise RuntimeError("Not enough tokens to measure decode throughput")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return "".join(visible), usage["prompt_tokens"], cached, first - start, decoded, seconds


def bench(api, model, tokens, prompt_tokens, omlx):
    prompts = _long_prompts(api, model, prompt_tokens, omlx) if prompt_tokens else QUESTIONS.items()
    print("task         prompt   cached    TTFT    decoded   tok/s   retrieval", flush=True)
    total = elapsed = failed = 0
    for name, prompt in prompts:
        text, count, cached, ttft, decoded, seconds = _sample(api, model, prompt, tokens)
        if prompt_tokens and count != prompt_tokens:
            raise RuntimeError(f"Server counted {count} tokens instead of {prompt_tokens}")
        retrieval = "-"
        if prompt_tokens:
            retrieval = "pass" if _json_answer(text) == [7139, 2801, 9463] else "FAIL"
            failed += retrieval == "FAIL"
        print(f"{name:11} {count:7} {cached:8} {ttft:6.2f}s {decoded:8} {decoded/seconds:7.2f}   {retrieval}", flush=True)
        total += decoded
        elapsed += seconds
    print(f"{total} decoded tokens / {elapsed:.3f}s = {total/elapsed:.2f} tok/s (prefill excluded)")
    if failed:
        raise RuntimeError(f"Three-value retrieval failed on {failed} of {len(QUESTIONS)} prompts.")
