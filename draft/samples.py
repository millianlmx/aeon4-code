"""Read one captured turn at a time, retaining only the draft's view of it."""

from dataclasses import dataclass
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from .objective import proposal_widths
from .replay import lookup_lengths


@dataclass(frozen=True)
class Sample:
    path: Path
    kind: str
    prompt: int
    domain: str = ""


@dataclass(frozen=True)
class Batch:
    context: mx.array
    anchors: mx.array
    tokens: mx.array
    widths: np.ndarray
    teacher_ids: mx.array
    teacher_logits: mx.array
    copied: mx.array


def split_samples(root, index):
    groups, files = {}, set()
    train, held = [], []
    for line in index.splitlines():
        row = json.loads(line)
        split, group = row["split"], row["group"]
        if split not in ("train", "held") or groups.setdefault(group, split) != split:
            raise ValueError(f"Invalid or overlapping split for {group!r}")
        path = (root / row["file"]).resolve(strict=True)
        if path.parent != root or path in files or path.suffix != ".npz":
            raise ValueError(f"Duplicate or invalid capture: {path}")
        files.add(path)
        sample = Sample(path, row["kind"], row["prompt"], row.get("domain", ""))
        (train if split == "train" else held).append(sample)
    if not train or not held:
        raise ValueError("Need captures from both train and held groups. Capture more distinct prompts.")
    return train, held


def load_turn(sample, config, *, training):
    with np.load(sample.path, allow_pickle=False) as data:
        ids, context = data["ids"], data["context"]
        teacher = data["teacher_ids"] if training else None
        scores = data["teacher_logits"] if training else None
    n, prompt = len(ids), sample.prompt
    if (prompt < 1 or n - prompt < config["block_size"] or ids.shape != (n,)
            or context.shape != (n - 1, config["hidden_size"])
            or ids.min() < 0 or ids.max() >= config["vocab_size"]):
        raise ValueError(f"Misaligned capture: {sample.path}")
    if training and (teacher.shape != (n - 1 - prompt, 32) or scores.shape != teacher.shape
                     or teacher.min() < 0 or teacher.max() >= config["vocab_size"]):
        raise ValueError(f"Misaligned teacher scores: {sample.path}")
    return ids, context, teacher, scores


def inputs(ids, context, anchors, window):
    begin = max(0, int(anchors[0]) - window)
    return (mx.array(context[begin:anchors[-1]], dtype=mx.bfloat16),
            mx.array(anchors - begin), proposal_widths(ids, anchors))


def batch(sample, count, rng, config):
    ids, context, teacher, scores = load_turn(sample, config, training=True)
    prompt, n, block = sample.prompt, len(ids), config["block_size"]

    # The first generated ID is the first anchor. The last proposal may be EOS.
    # Use one shared context window, even when a rollout spans thousands of tokens.
    stop = n - block + 1
    start = rng.randint(prompt, max(prompt, stop - 512))
    choices = range(start, min(start + 512, stop))
    anchors = np.array(sorted(rng.sample(choices, min(count, len(choices)))), dtype=np.int32)
    positions = anchors[:, None] + np.arange(block)
    offsets = positions[:, :-1] - prompt
    features, relative, widths = inputs(ids, context, anchors, config["sliding_window"])
    return Batch(
        features, relative, mx.array(ids[positions], dtype=mx.int32), widths,
        mx.array(teacher[offsets], dtype=mx.int32), mx.array(scores[offsets], dtype=mx.float32),
        mx.array(lookup_lengths(ids, anchors)),
    )
