"""Capture Qwen4 projection inputs on local oMLX Python source.

./py calibrate.py BASE_PATH OUT.npz --tokens 2048

Dense entries are uncentered 64-channel blocks E[x x.T]. Their diagonals
are E[x**2] in input-channel order. Routed down projections store only
E[x**2], pooled over all selected expert rows before router weighting.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import mlx.core as mx
    import numpy as np


GROUP = 64
WINDOW = 256
# Start inside implementations rather than repeatedly sampling imports. Neither
# Splash nor oMLX's custom_kernels (the two KL sources) is in this list.
SOURCES = (
    ("cache/paged_cache.py", "popleft_n"),
    ("api/audio_routes.py", "_read_upload"),
    ("cluster/transport.py", "_parse_thunderbolt_speed"),
    ("scheduler.py", "_make_suppress_logits_processor"),
    ("adapter/output_parser.py", "_serialize_minimax_tool_arguments"),
    ("cache/boundary_snapshot_store.py", "_decode_gdn_state_array"),
    ("websearch.py", "sanitize_result"),
    ("api/utils.py", "_extract_text_from_content_list"),
)


def load_model(path: Path):
    from omlx.model_settings import ModelSettings
    from omlx.utils.model_loading import maybe_apply_pre_load_patches
    from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load
    from mlx_vlm.utils import load

    path = path.expanduser().resolve(strict=True)
    maybe_apply_pre_load_patches(
        str(path), model_settings=ModelSettings(qwen4_ple_ssd_offload=True), for_vlm=True
    )
    with _force_qwen4_exp_sanitize_on_load(path):
        model, proc = load(str(path))
    return model, getattr(proc, "tokenizer", proc)


def _windows(tokenizer, path: Path, function: str):
    with path.open(encoding="utf-8") as source:
        for first in source:
            if f"def {function}(" in first:
                break
        else:
            raise ValueError(f"Missing calibration source: {path}:{function}")
        while first:
            text = first + "".join(source.readlines(8192))
            ids = tokenizer.encode(text, add_special_tokens=False)
            for i in range(0, len(ids) - WINDOW + 1, WINDOW):
                yield ids[i : i + WINDOW]
            first = next(source, "")


def code_sequences(tokenizer, tokens: int):
    import omlx

    if tokens <= 0:
        raise ValueError("tokens must be positive")
    root = Path(omlx.__file__).parent
    streams = deque((name, _windows(tokenizer, root / name, fn)) for name, fn in SOURCES)
    # Balance the windows so a short tail doesn't select a fused decode kernel.
    remaining = (tokens + WINDOW - 1) // WINDOW
    while remaining:
        if not streams:
            raise ValueError(f"Exhausted calibration source with {tokens} tokens left")
        name, stream = streams.popleft()
        ids = next(stream, None)
        if ids is None:
            continue
        streams.append((name, stream))
        size = (tokens + remaining - 1) // remaining
        del ids[size:]
        yield name, ids
        tokens -= size
        remaining -= 1


@dataclass
class _Target:
    path: str
    width: int
    routes: int | None = None
    experts: int = 0
    rows: int = 0
    total: mx.array | None = None


@contextmanager
def _observe(cls, targets, record):
    # Preserve the actual modules, quantization metadata and routing. Python
    # looks up __call__ on the type, so filter by instance and restore on exit.
    original = cls.__call__

    def observed(module, x, *args, **kwargs):
        target = targets.get(id(module))
        if target is not None:
            indices = args[0] if args else kwargs.get("indices")
            record(target, x, indices)
        return original(module, x, *args, **kwargs)

    cls.__call__ = observed
    try:
        yield
    finally:
        cls.__call__ = original


def _targets(lm, dense_cls, routed_cls):
    targets = {}

    def add(path, module, routes=None):
        cls = dense_cls if routes is None else routed_cls
        rank = 2 if routes is None else 3
        if not isinstance(module, cls) or module.weight.ndim != rank:
            if routes is not None:
                return
            raise ValueError(f"{path}: expected a {rank}D quantized projection, got {type(module).__name__}")
        width = module.scales.shape[-1] * module.group_size
        if routes is None and width % GROUP:
            raise ValueError(f"{path}: cannot split {width} input channels into groups of {GROUP}")
        targets[id(module)] = _Target(path, width, routes, module.num_experts if routes else 0)

    add("lm_head", getattr(lm, "lm_head", None))
    for i, layer in enumerate(lm.model.layers):
        prefix = f"model.layers.{i}"
        if layer.is_linear:
            attention, names = "linear_attn", ("in_proj_qkv", "in_proj_z", "out_proj")
        else:
            attention, names = "self_attn", ("q_proj", "o_proj")
        for name in names:
            add(f"{prefix}.{attention}.{name}", getattr(getattr(layer, attention), name, None))
        for branch in ("attn_hyper_connection", "mlp_hyper_connection"):
            for name in ("input_mix_weight_up", "input_mix_weight_down"):
                add(f"{prefix}.{branch}.{name}", getattr(getattr(layer, branch), name))
        mlp = layer.mlp
        for name in ("gate_proj", "up_proj", "down_proj"):
            add(f"{prefix}.mlp.shared_expert.{name}", getattr(mlp.shared_expert, name, None))
        add(f"{prefix}.mlp.switch_mlp.down_proj", getattr(mlp.switch_mlp, "down_proj", None), mlp.top_k)
    return targets


def capture(model, tokenizer, tokens: int = 2048) -> dict[str, np.ndarray]:
    """Run single-process calibration. Do not run concurrent model calls during capture."""
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear

    lm = model.language_model
    targets = _targets(lm, nn.QuantizedLinear, QuantizedSwitchLinear)
    required = [t for t in targets.values() if t.routes is None]
    pending = []
    last_x = last_old = last_new = None

    def record(target, x, indices):
        nonlocal last_x, last_old, last_new
        if x.shape[-1] != target.width:
            raise ValueError(f"{target.path}: expected {target.width} input channels, got {x.shape}")
        target.rows += x.size // target.width
        # Consecutive QKV/Z and gate/up calls share both the current input and
        # their previous total. Never infer a call from its sibling's presence.
        if target.routes is None and x is last_x and target.total is last_old:
            target.total = last_new
            return
        rows = x.reshape(-1, target.width).astype(mx.float32)
        if target.routes is None:
            blocks = rows.reshape(-1, target.width // GROUP, GROUP).transpose(1, 0, 2)
            update = blocks.transpose(0, 2, 1) @ blocks
        else:
            if indices is None or indices.size != rows.shape[0]:
                raise ValueError(f"{target.path}: missing or misaligned expert routes")
            sums = mx.zeros((target.experts, target.width), dtype=mx.float32)
            update = sums.at[indices.reshape(-1)].add(mx.square(rows))
        previous = target.total
        target.total = update if previous is None else previous + update
        last_x = x if target.routes is None else None
        last_old, last_new = previous, target.total
        pending.append(target.total)
        # Cut the lazy graph every few layers, not just at sequence boundaries.
        if len(pending) >= 16:
            mx.eval(*pending)
            pending.clear()

    done = 0
    with _observe(nn.QuantizedLinear, targets, record), _observe(QuantizedSwitchLinear, targets, record):
        for source, ids in code_sequences(tokenizer, tokens):
            # Uncached prefill avoids verify/decode fusions. The actual lm_head
            # receives every row, but its unused lazy logits need not be evaluated.
            lm(mx.array([ids]))
            last_x = last_old = last_new = None
            if pending:
                mx.eval(*pending)
                pending.clear()
            done += len(ids)
            missed = [f"{t.path} ({t.rows}/{done})" for t in required if t.rows != done]
            if missed:
                raise RuntimeError(
                    f"Dense coverage {len(required) - len(missed)}/{len(required)}. "
                    "Check for fused projection bypasses: " + ", ".join(missed)
                )
            print(f"{done}/{tokens} tokens: {source}", flush=True)

    routed = [t for t in targets.values() if t.routes is not None and t.rows == done * t.routes]
    print(f"Coverage: {len(required)}/{len(required)} dense at {done} rows each, "
          f"{len(routed)}/{len(lm.model.layers)} routed down at full top-k coverage", flush=True)
    for t in targets.values():
        if t.routes is not None and t.rows != done * t.routes:
            print(f"Omitting {t.path}: {t.rows}/{done * t.routes} routed rows", flush=True)

    means = {}
    result = {}
    for t in required + routed:
        key = (id(t.total), t.rows)
        if key not in means:
            totals = t.total
            if t.experts:
                # Give infrequently selected experts a floor of 16 pooled observations.
                totals = totals + (16.0 / t.rows) * mx.sum(totals, axis=0, keepdims=True)
            mean = np.asarray(totals / t.rows)
            if not np.isfinite(mean).all():
                raise ValueError(f"{t.path}: non-finite activation moments")
            means[key] = mean
        result[t.path] = means[key]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_path", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, default=2048)
    args = parser.parse_args()
    if args.tokens <= 0:
        parser.error("--tokens must be positive")

    import numpy as np

    model, tokenizer = load_model(args.base_path)
    arrays = capture(model, tokenizer, args.tokens)
    np.savez(args.output, **arrays)
    print(f"Saved {len(arrays)} projections to {args.output}")


if __name__ == "__main__":
    main()
