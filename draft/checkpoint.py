"""Qwen4 DFlash2 checkpoint contract. Normal launcher use needs no MLX import."""

import hashlib
import json
from pathlib import Path
import shutil
import tempfile


FROZEN = ("fc.weight", "hidden_norm.weight")
TAPS = [19, 23, 27, 31, 35]


def read_config(draft: Path):
    config = json.loads((draft / "config.json").read_text())
    flash = config.get("dflash_config") or {}
    geometry = {
        "hidden_size": 2048, "intermediate_size": 6144, "vocab_size": 248320,
        "num_hidden_layers": 5, "num_attention_heads": 16, "num_key_value_heads": 2,
        "head_dim": 128, "is_causal": True, "sliding_window": 2048, "block_size": 8,
        "rope_theta": 10000000, "rms_norm_eps": 1e-6,
    }
    selection = {
        "target_layer_ids": TAPS, "selector_rank": 256, "selector_top_k": 16,
        "conv_kernel_size": 2, "conv_group_size": 16, "mask_token_id": 248077, "block_size": 8,
    }
    for section, required in ((config, geometry), (flash, selection)):
        for name, value in required.items():
            if section.get(name) != value:
                raise ValueError(f"{draft}: expected Qwen4 DFlash2 {name}={value}, got {section.get(name)!r}")
    if flash.get("target_hidden_reduction") not in (None, "next_layer_mix"):
        raise ValueError("Qwen4 drafts must read the next attention mix")
    if config.get("quantization") or config.get("quantization_config") or not (draft / "model.safetensors").is_file():
        raise ValueError(f"{draft}: expected a single BF16 DFlash2 model.safetensors")
    return config


def draft_id(draft: Path):
    # The captured context has already passed through this draft's frozen projection.
    with (draft / "model.safetensors").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256")
    digest.update((draft / "config.json").read_bytes())
    return digest.hexdigest()


def splash_weights(weights):
    """Simulate Splash's on-load conversion, with a straight-through gradient."""
    import mlx.core as mx

    @mx.custom_function
    def affine(x):
        packed = mx.quantize(x, group_size=64, bits=4)
        return mx.dequantize(*packed, group_size=64, bits=4)

    @affine.vjp
    def backward(primals, cotangent, output):
        return cotangent

    result = {}
    for name, value in weights.items():
        value = value.astype(mx.bfloat16)
        # DraftCheckpoint.cpp packs projections, not the selector's codebooks,
        # convolution bases or norms. Never save the rounded simulation to disk.
        if value.ndim == 2 and name.endswith(".weight"):
            value = affine(value)
        result[name] = value
    return result


def save_tensors(path, tensors, metadata=None):
    import mlx.core as mx

    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        mx.save_safetensors(staged, tensors, metadata=metadata)
        staged.replace(path)


def export(source, output, weights, step):
    """Publish the original architecture, with no target tensors or optimizer state."""
    import mlx.core as mx

    if not output.exists():
        output.mkdir()
        for name in ("config.json", "LICENSE", "NOTICE"):
            if (source / name).is_file():
                shutil.copyfile(source / name, output / name)
    converted = {key: value.astype(mx.bfloat16) for key, value in weights.items()}
    save_tensors(output / "model.safetensors", converted, {"format": "pt", "step": str(step)})
