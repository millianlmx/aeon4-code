"""Fine-tune a Qwen4 DFlash2 checkpoint from an offline AEON4 capture."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from . import objective
from .checkpoint import FROZEN, draft_id, export, read_config, save_tensors, splash_weights
from .head import VocabHead
from .replay import Replay
from .samples import batch, inputs, load_turn, split_samples


def _replay_turn(weights, config, embedding, head, sample, count):
    ids, context, _, _ = load_turn(sample, config, training=False)
    replay = Replay(ids, sample.prompt)
    while replay.position < len(ids) - 1:
        # Score consecutive possible starts together. Only consume starts the
        # previous verification actually reached, including a partial last block.
        first = replay.position
        end = min(first + count, len(ids) - 1)
        anchors = np.arange(first, end, dtype=np.int32)
        features, relative, widths = inputs(ids, context, anchors, config["sliding_window"])
        candidates, scores = objective.lattice(weights, config, embedding, head, features, relative,
                                               mx.array(ids[first:end]), widths)
        mx.eval(candidates, scores)
        candidates, scores = np.asarray(candidates), np.asarray(scores)
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite selector logits on {sample.path}")
        while replay.position < end:
            offset = replay.position - first
            replay.step(candidates[offset], scores[offset])
    return replay.totals


def _validation(params, config, embedding, head, held, count):
    weights = splash_weights(params)
    mx.eval(weights)
    totals = Counter()
    kinds, domains = defaultdict(Counter), defaultdict(Counter)
    for sample in held:
        turn = _replay_turn(weights, config, embedding, head, sample, count)
        totals.update(turn)
        kinds[sample.kind].update(turn)
        if sample.domain:
            domains[sample.domain].update(turn)

    def summary(stats):
        return dict(retained=stats["retained"], cycles=stats["cycles"],
                    tokens_per_cycle=stats["retained"] / stats["cycles"],
                    estimated_tokens_per_ms=stats["retained"] / stats["cost_ms"])

    return {
        **totals, **summary(totals),
        "by_kind": {k: summary(v) for k, v in kinds.items()},
        "by_domain": {k: summary(v) for k, v in domains.items()},
    }


def _rate(step, steps, peak):
    warm = min(300, max(1, steps // 20))
    if step <= warm:
        return peak * step / warm
    phase = (step - warm) / (steps - warm)
    return peak * (0.51 + 0.49 * math.cos(math.pi * phase))


def _save_state(path, params, optimizer, run, best):
    state = optimizer.state
    tensors = {"step": state["step"], "learning_rate": state["learning_rate"]}
    for name, value in params.items():
        tensors["param." + name] = value
        for key in ("m", "v"):
            tensors[key + "." + name] = state[name][key]
    save_tensors(path, tensors, {"run": run, "best": str(best)})


def _restore(path, names, optimizer, run):
    tensors, metadata = mx.load(path, return_metadata=True)
    if metadata["run"] != run:
        raise ValueError("Use the original draft, capture and training options to resume")
    params = {name: tensors["param." + name] for name in names}
    state = {name: {key: tensors[key + "." + name] for key in ("m", "v")} for name in params}
    optimizer.state = dict(state, step=tensors["step"], learning_rate=tensors["learning_rate"])
    return params, int(optimizer.step.item()), float(metadata["best"])


def _epochs(samples, seed, consumed):
    epoch, offset = divmod(consumed, len(samples))
    while True:
        order = list(samples)
        random.Random(f"{seed}:epoch:{epoch}").shuffle(order)
        for i in range(offset, len(order)):
            yield order[i]
        epoch, offset = epoch + 1, 0


@mx.compile
def _retain(updated, original, pull):
    return updated + pull * (original - updated)


def _step(params, optimizer, loss_and_grad, samples, config, step, args, stream, original):
    rng = random.Random(f"{args.seed}:{step}")
    total, grads = 0.0, None
    for _ in range(args.accumulate):
        sample = next(stream) if stream is not None else rng.choice(samples)
        data = batch(sample, args.anchors, rng, config)
        loss, new = loss_and_grad(params, data)
        total = total + loss
        grads = new if grads is None else {key: value + new[key] for key, value in grads.items()}
        mx.eval(total, grads)
    if args.accumulate > 1:
        grads = {k: g / args.accumulate for k, g in grads.items()}
    grads, norm = optim.clip_grad_norm(grads, 1.0)
    rate = _rate(step, args.steps, args.rate)
    optimizer.learning_rate = rate
    updated = optimizer.apply_gradients(grads, params)
    if original is not None:
        pull = mx.array(args.anchor_pull * rate / args.rate, dtype=mx.float32)
        updated = {k: _retain(v, original[k], pull) for k, v in updated.items()}
    mx.eval(norm, updated, optimizer.state)
    value = total.item() / args.accumulate
    if not math.isfinite(value) or not math.isfinite(norm.item()):
        raise ValueError(f"Non-finite training loss or gradient at step {step}. Previous checkpoint retained.")
    return updated, value


def train(args):
    source = args.draft.expanduser().resolve(strict=True)
    root = args.capture.expanduser().resolve(strict=True)
    out = args.output.expanduser().resolve()
    if out == root or out == source or root in out.parents or source in out.parents:
        raise ValueError("Use a separate output directory outside both inputs")
    config = read_config(source)
    manifest = (root / "manifest.json").read_bytes()
    if json.loads(manifest)["draft_id"] != draft_id(source):
        raise ValueError("Feature projection differs: use the same starting draft as capture")
    index = (root / "index.jsonl").read_bytes()
    samples, held = split_samples(root, index.decode())
    held = random.Random(args.seed).sample(held, min(len(held), args.held))
    settings = {k: v for k, v in vars(args).items() if k not in ("draft", "capture", "output", "resume")}
    for key in ("anchor_pull", "shuffle_epochs"):
        if not settings[key]:
            del settings[key]
    settings["objective"] = "tree-replay-v1"
    run = hashlib.sha256(manifest + index + json.dumps(settings, sort_keys=True).encode()).hexdigest()
    state_path = out / "resume.safetensors"
    if args.resume and not state_path.is_file():
        raise ValueError(f"No resumable checkpoint at {state_path}")
    if not args.resume and out.exists():
        raise FileExistsError(f"{out} already exists. Use a new directory or --resume")

    shared = mx.load(root / "shared.safetensors")
    embedding = shared["embedding"]
    if embedding.shape != (config["vocab_size"], config["hidden_size"]):
        raise ValueError("Capture has an incompatible embedding matrix")
    head = VocabHead(shared, config["vocab_size"], config["hidden_size"])
    start = mx.load(source / "model.safetensors")
    if any(w.dtype != mx.bfloat16 for w in start.values()):
        raise ValueError("Train from a BF16 DFlash2 release, not a prequantized draft")
    frozen = {key: start.pop(key) for key in FROZEN}
    optimizer = optim.AdamW(args.rate, betas=[0.9, 0.95], bias_correction=True, weight_decay=0.0)
    if args.resume:
        params, completed, best = _restore(state_path, start, optimizer, run)
    else:
        params = {name: value.astype(mx.float32) for name, value in start.items()}
        completed, best = 0, None
    original = start if args.anchor_pull else None
    del start
    stream = _epochs(samples, args.seed, completed * args.accumulate) if args.shuffle_epochs else None
    mx.eval(params, frozen, shared)
    out.mkdir(parents=True, exist_ok=args.resume)

    def objective_for_batch(parameters, data):
        return objective.loss(splash_weights(parameters), config, embedding, head, data)

    loss_and_grad = mx.value_and_grad(objective_for_batch)

    def validate(step):
        result = _validation(params, config, embedding, head, held, args.anchors)
        line = json.dumps({"step": step, **result}, sort_keys=True)
        print(line, flush=True)
        with (out / "validation.jsonl").open("a") as log:
            log.write(line + "\n")
        return result["estimated_tokens_per_ms"]

    print(f"{len(samples)} training turns, {len(held)} held out for scoring. Starting at step {completed}.", flush=True)
    if completed == 0:
        best = validate(0)
    for step in range(completed + 1, args.steps + 1):
        params, value = _step(params, optimizer, loss_and_grad, samples, config, step, args, stream, original)
        if step == 1 or step % 20 == 0:
            print(f"step {step}/{args.steps} loss {value:.5f}", flush=True)
        if step % args.every == 0 or step == args.steps:
            score = validate(step)
            if score > best:
                export(source, out / "best", frozen | params, step)
                best = score
            export(source, out / "last", frozen | params, step)
            _save_state(state_path, params, optimizer, run, best)
    if (out / "best").exists():
        print(f"Improved held-out tree replay: {out / 'best'} (not a speed measurement)")
    else:
        print("No improvement over the original draft. Keep the original for serving.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draft", type=Path, help="starting BF16 DFlash2 directory used by capture")
    parser.add_argument("capture", type=Path, help="directory written by draft.capture")
    parser.add_argument("output", type=Path, help="new training directory, or existing one with --resume")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--anchors", type=int, default=16, help="blocks per turn, 1 to 64")
    parser.add_argument("--accumulate", type=int, default=2, help="turns per optimizer update")
    parser.add_argument("--rate", type=float, default=3e-5, help="peak Adam learning rate")
    parser.add_argument("--shuffle-epochs", action="store_true", help="visit each turn once per shuffled epoch")
    parser.add_argument("--anchor-pull", type=float, default=0.0,
                        help="fraction pulled toward the starting draft per update at peak rate, in [0, 1)")
    parser.add_argument("--held", type=int, default=64, help="maximum held-out turns to score")
    parser.add_argument("--every", type=int, default=500, help="steps between validation and checkpoint writes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="resume the last complete optimizer checkpoint")
    args = parser.parse_args()
    if not 1 <= args.anchors <= 64 or min(args.every, args.steps, args.accumulate, args.held) <= 0:
        parser.error("counts must be positive and --anchors cannot exceed 64")
    if not math.isfinite(args.rate) or args.rate <= 0:
        parser.error("--rate must be positive and finite")
    if not 0 <= args.anchor_pull < 1:
        parser.error("--anchor-pull must be in [0, 1)")
    train(args)


if __name__ == "__main__":
    main()
