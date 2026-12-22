"""Capture greedy AEON4-Code continuations and frozen DFlash2 features locally."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np


PREFILL = 256
TOP_K = 32
BLOCK = 8


def _prompts(path, limit):
    rows = []
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not (isinstance(row, dict)
                    and all(isinstance(row.get(k), str) and row[k].strip() for k in ('kind', 'group'))
                    and isinstance(row.get('messages'), list) and row['messages']
                    and all(isinstance(m, dict) for m in row['messages'])
                    and isinstance(row.get('tools', []), list)
                    and all(isinstance(t, dict) for t in row.get('tools', []))):
                raise ValueError(f'{path}:{number}: expected kind, group, messages and optional tools')
            rows.append(row)
            digest.update(line)
            if len(rows) == limit:
                break
    if not rows:
        raise ValueError(f'No prompts in {path}')
    return rows, digest.hexdigest()


def _stops(target, tokenizer):
    # mlx-vlm combines the text config and tokenizer EOS. Include the generation
    # config too: Qwen4 stops on both <|im_end|> and <|endoftext|>.
    ids = set(tokenizer.stopping_criteria.eos_token_ids)
    config = target / 'generation_config.json'
    if config.is_file():
        extra = json.loads(config.read_text()).get('eos_token_id', [])
        ids.update([extra] if isinstance(extra, int) else extra)
    if not ids:
        raise ValueError('Missing target stop tokens')
    return ids


@contextmanager
def _attention_inputs(layers, tap_ids):
    # Both oMLX and stock mlx-vlm call the attention child with the *next*
    # layer's mixed input. Their ordinary hidden_sink taps use a different mixer.
    # Replace only these five instance dictionary entries, never the classes.
    inputs = {}
    with ExitStack() as stack:
        for index in tap_ids:
            layer = layers[index + 1]
            key = 'linear_attn' if layer.is_linear else 'self_attn'
            attention = layer[key]

            def observe(mixed, *args, call=attention, tap=index, **kwargs):
                inputs[tap] = mixed[0]
                return call(mixed, *args, **kwargs)

            stack.callback(layer.__setitem__, key, attention)
            layer[key] = observe
        yield inputs


def _continue(prompt, first, stops, context, step):
    """The last sampled ID is a label, never an input to another forward."""
    p = len(prompt)
    ids = np.empty(len(context) + 1, dtype=np.int32)
    ids[:p] = prompt
    ids[p] = first
    top = np.empty((len(context) - p, TOP_K), dtype=np.int32)
    scores = np.empty(top.shape, dtype=np.float32)
    n = 0
    token = first
    while n < len(top) and token not in stops:
        token, context[p + n], top[n], scores[n] = step(token, p + n)
        n += 1
        ids[p + n] = token
    if n + 1 < BLOCK:
        return None

    context = context[:p + n]
    top, scores = top[:n], scores[:n]
    if not np.isfinite(scores).all() or not np.isfinite(context).all():
        raise ValueError('Non-finite target logits or projected features')
    # Partition order is undefined. Sort only the retained rows, with the exact
    # greedy ID first even when more than TOP_K IDs tie for the maximum.
    labels = ids[p + 1:p + n + 1]
    rank = -scores
    rank[top == labels[:, None]] = -np.inf
    order = rank.argsort(axis=1)
    top = np.take_along_axis(top, order, axis=1)
    top[:, 0] = labels
    return dict(ids=ids[:p + n + 1], context=context, teacher_ids=top,
                teacher_logits=np.take_along_axis(scores, order, axis=1))


def _rollout(lm, head, weights, tap_ids, taps, prompt, stops, max_tokens):
    import mlx.core as mx
    from .network import project

    cache = lm.make_cache()
    context = np.empty((len(prompt) + max_tokens - 1, lm.args.hidden_size), dtype=np.float16)

    def forward(tokens, start):
        taps.clear()
        positions = mx.arange(start, start + len(tokens), dtype=mx.int32)[None]
        # Call the backbone directly: no [prompt, vocab] head, MTP verify path
        # or batch-invariant shortcut bypassing the attention modules.
        hidden = lm.model(mx.array([tokens], dtype=mx.int32), cache=cache, position_ids=positions)
        features = mx.concatenate([taps[i] for i in tap_ids], axis=-1)
        return hidden[0, -1:], project(weights, features).astype(mx.float16)

    for start in range(0, len(prompt), PREFILL):
        end = min(start + PREFILL, len(prompt))
        last, projected = forward(prompt[start:end], start)
        mx.eval(projected, [c.state for c in cache])
        context[start:end] = np.asarray(projected)
    first = int(mx.argmax(head(last)).item())
    del last, projected

    def step(token, position):
        last, projected = forward([token], position)
        logits = head(last)[0]
        greedy = mx.argmax(logits)
        indices = mx.argpartition(logits, logits.size - TOP_K)[-TOP_K:]
        scores = logits[indices]
        indices = indices.astype(mx.int32)
        mx.eval(greedy, projected, indices, scores)
        return int(greedy.item()), np.asarray(projected)[0], np.asarray(indices), np.asarray(scores)

    return _continue(prompt, first, stops, context, step)


def _shared(embedding, tensors, path):
    import mlx.core as mx
    from .checkpoint import save_tensors

    if hasattr(embedding, 'scales'):
        table = mx.dequantize(embedding.weight, embedding.scales, embedding.biases,
                              embedding.group_size, embedding.bits, embedding.mode, dtype=mx.bfloat16)
    else:
        table = embedding.weight.astype(mx.bfloat16)
    save_tensors(path, {'embedding': table, **tensors})


def _stamp(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _target_id(target):
    # Detect local shard replacement and in-place edits without rereading 35 GB.
    names = {'.safetensors', '.model', '.json', '.py', '.jinja', '.txt'}
    files = {f.name: _stamp(f) for f in target.iterdir() if f.suffix in names and f.is_file()}
    if 'config.json' not in files or not any(name.endswith('.safetensors') for name in files):
        raise ValueError(f'Expected a local MLX checkpoint at {target}')
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _atomic_text(path, text):
    temp = path.with_name('.' + path.name)
    temp.write_text(text, encoding='utf-8')
    temp.replace(path)


def _filename(i):
    return f'{i:06d}.npz'


def _resume(output, identity):
    manifest = output / 'manifest.json'
    if not manifest.exists():
        if any(output.iterdir()):
            raise ValueError(f'Refusing to overwrite a nonempty directory: {output}')
        state = dict(identity, shared=None, samples={})
        _atomic_text(manifest, json.dumps(state))
        return state

    state = json.loads(manifest.read_text())
    if any(state.get(k) != v for k, v in identity.items()):
        raise ValueError('Capture inputs or settings changed. Use a new output directory.')
    shared = output / 'shared.safetensors'
    if not shared.is_file() or state['shared'] != _stamp(shared):
        state['shared'] = None
    # A recorded null is an intentionally skipped prompt. Never trust an
    # unrecorded archive left between the atomic archive and manifest renames.
    for key, record in list(state['samples'].items()):
        path = output / _filename(int(key))
        if record is not None and (not path.is_file() or record['stamp'] != _stamp(path)):
            del state['samples'][key]
    return state


def _index(rows, samples):
    valid = [(i, row) for i, row in enumerate(rows) if samples[str(i)] is not None]
    # A group is indivisible, even if a custom corpus mixes tags within it.
    domains = {}
    for _, row in valid:
        group, tag = row['group'], row.get('domain')
        tag = tag if isinstance(tag, str) and tag.strip() else None
        if domains.setdefault(group, tag) != tag:
            domains[group] = None
    groups = sorted(domains, key=lambda g: hashlib.sha256(g.encode()).digest())
    buckets = {}
    for group in groups:
        buckets.setdefault(domains[group], []).append(group)
    if len(buckets) == len(groups):  # All tags are singletons. Split globally.
        buckets = {None: groups}
    held = set()
    for bucket in buckets.values():
        if len(bucket) > 1:
            held.update(bucket[:max(1, (len(bucket) + 4) // 8)])
    records = []
    for i, row in valid:
        group = row['group']
        record = dict(file=_filename(i), kind=row['kind'], group=group, prompt=samples[str(i)]['prompt'],
                      split='held' if group in held else 'train')
        if domains[group]:
            record['domain'] = domains[group]
        records.append(record)
    return records


def _capture(args, config, rows, state):
    import mlx.core as mx
    from quantize.calibrate import load_model
    from .checkpoint import FROZEN, splash_weights
    from .head import VocabHead, head_tensors

    output = args.output
    manifest = output / 'manifest.json'
    model, tokenizer = load_model(args.target)
    lm = model.language_model
    if (lm.args.model_type != 'qwen4_moe_text' or lm.args.hidden_size != config['hidden_size']
            or lm.args.vocab_size != config['vocab_size'] or lm.args.tie_word_embeddings):
        raise ValueError('Expected an untied AEON4-Code Qwen4 target matching the draft')
    stops = _stops(args.target, tokenizer)
    max_prompt = min(args.max_prompt, lm.args.max_position_embeddings - args.max_tokens)
    tensors = head_tensors(lm.lm_head)
    head = VocabHead(tensors, config['vocab_size'], config['hidden_size'])
    if state['shared'] is None:
        shared = output / 'shared.safetensors'
        _shared(lm.model.embed_tokens, tensors, shared)
        mx.clear_cache()
        state['shared'] = _stamp(shared)
        _atomic_text(manifest, json.dumps(state))

    draft = mx.load(str(args.draft / 'model.safetensors'))
    weights = {key: draft[key] for key in FROZEN}
    del draft
    weights = splash_weights(weights)
    mx.eval(weights)
    tap_ids = config['dflash_config']['target_layer_ids']
    with _attention_inputs(lm.model.layers, tap_ids) as taps:
        for i, row in enumerate(rows):
            if str(i) in state['samples']:
                continue
            # Qwen4's Python template tokenizes segments separately. Encoding a
            # rendered string instead changes IDs at control-token boundaries.
            prompt = tokenizer.apply_chat_template(
                row['messages'], tools=row.get('tools'), add_generation_prompt=True,
                tokenize=True, return_dict=False, reasoning_effort='off',
            )
            result = None
            status = f'skipped prompt of {len(prompt)} tokens'
            if 0 < len(prompt) <= max_prompt:
                result = _rollout(lm, head, weights, tap_ids, taps, prompt, stops, args.max_tokens)
                status = 'skipped short continuation'
            record = None
            if result is not None:
                temp = output / '.sample.npz'
                np.savez(temp, **result)
                path = output / _filename(i)
                temp.replace(path)
                record = {'prompt': len(prompt), 'stamp': _stamp(path)}
                status = f'{len(prompt)} prompt + {len(result["ids"]) - len(prompt)} generated'
            state['samples'][str(i)] = record
            _atomic_text(manifest, json.dumps(state))
            print(f'{i + 1}/{len(rows)}: {status}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('target', 'draft', 'prompts', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument('--max-prompt', type=int, default=4096)
    parser.add_argument('--limit', type=int, help='Use the first N input prompts')
    args = parser.parse_args()
    if not BLOCK <= args.max_tokens <= 4096:
        parser.error(f'--max-tokens must be between {BLOCK} and 4096')
    if args.max_prompt < 1 or (args.limit is not None and args.limit < 1):
        parser.error('--max-prompt and --limit must be positive')

    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from .checkpoint import draft_id, read_config

    args.target = args.target.expanduser().resolve(strict=True)
    args.draft = args.draft.expanduser().resolve(strict=True)
    output = args.output = args.output.expanduser().resolve()
    config = read_config(args.draft)
    rows, digest = _prompts(args.prompts.expanduser(), args.limit)
    identity = dict(version=2, target=str(args.target), target_id=_target_id(args.target),
                    draft_id=draft_id(args.draft), prompts_sha256=digest, max_tokens=args.max_tokens,
                    max_prompt=args.max_prompt, prefill=PREFILL, top_k=TOP_K, reasoning_effort='off')
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(output, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = _resume(output, identity)
        index = output / 'index.jsonl'
        if state['shared'] is None or len(state['samples']) != len(rows):
            index.unlink(missing_ok=True)
            _capture(args, config, rows, state)
        records = _index(rows, state['samples'])
        if not records:
            raise ValueError('No usable continuations. Check the prompts and token limits.')
        _atomic_text(index, ''.join(json.dumps(row) + '\n' for row in records))
        held = sum(r['split'] == 'held' for r in records)
        print(f'{len(records) - held} train, {held} held, {len(rows) - len(records)} skipped: {index}')
    finally:
        os.close(fd)


if __name__ == '__main__':
    main()
