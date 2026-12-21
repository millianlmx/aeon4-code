"""Build an AEON4 variant without mutating its parent. First matching regex wins.

./py build_variant.py BASE OUT --moments code.npz 'linear_attn[.](in_proj_qkv|in_proj_z|out_proj)$=4' 'lm_head=4'
Use --clone when installing a standalone APFS model. Trial shards link to the source.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import mlx.core as mx
import numpy as np

from fit_q4 import fit

INDEX = 'model.safetensors.index.json'


def _clone(source, dest):
    # APFS clones own their files even if the parent is deleted or updated.
    clone = ctypes.CDLL(None, use_errno=True).clonefile
    clone.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    if clone(os.fsencode(source.resolve(strict=True)), os.fsencode(dest), 0):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(source))


def _rewrite(src, dst, modules, moments, corr):
    tensors, metadata = mx.load(str(src), return_metadata=True)
    saved = 0
    for name, old, bits in modules:
        prefix = 'language_model.' + name
        keys = [f'{prefix}.{s}' for s in ('weight', 'scales', 'biases')]
        inputs = [tensors[k] for k in keys]
        if old.get('mode', 'affine') != 'affine' or old['group_size'] != 64:
            raise ValueError(f'{name} is not affine g64')
        w = mx.dequantize(*inputs, group_size=64, bits=old['bits'])
        if moments is not None:
            if bits != 4:
                raise ValueError('Calibrated fitter only writes 4-bit affine weights')
            outputs = fit(w, moments[name], corr)
        else:
            outputs = mx.quantize(w, group_size=64, bits=bits)
        mx.eval(*outputs)
        saved += sum(t.nbytes for t in inputs) - sum(t.nbytes for t in outputs)
        tensors.update(zip(keys, outputs, strict=True))
    mx.save_safetensors(str(dst), tensors, metadata=metadata)
    return saved


def build(src, out, rules, moments, corr, clone):
    cfg = json.loads((src / 'config.json').read_text())
    idx = json.loads((src / INDEX).read_text())
    wm = idx['weight_map']
    changes = {}
    for key, old in list(cfg['quantization'].items()):
        if not isinstance(old, dict) or key.startswith('mtp.') or key == 'model.embed_tokens':
            continue
        bits = next((b for rx, b in rules if rx.search(key)), None)
        if bits is None or bits == old['bits']:
            continue
        if not 4 <= bits < old['bits']:
            raise ValueError(f'Unsupported change for {key}: {old["bits"]} -> {bits}')
        if moments is not None and key not in moments:
            raise KeyError(f'No activation measurements for {key}')
        shard, = {wm[f'language_model.{key}.{part}'] for part in ('weight', 'scales', 'biases')}
        changes.setdefault(shard, []).append((key, old, bits))
        for field in ('quantization', 'quantization_config'):
            if isinstance(cfg.get(field), dict) and key in cfg[field]:
                cfg[field][key] = dict(old, bits=bits)
    if not changes:
        raise ValueError('No matching lower-precision projections')
    if out.exists() or out.is_symlink() or src in out.parents:
        raise FileExistsError('Use a new directory outside the source model')
    out.parent.mkdir(parents=True, exist_ok=True)
    saved = 0
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.fit-') as scratch:
        stage = Path(scratch)
        for f in sorted(src.iterdir()):
            if f.name.startswith('.') or f.name in {INDEX, 'config.json', 'SHA256SUMS', 'quantization.json', 'README.md'}:
                continue
            dest = stage / f.name
            if f.name in changes:
                saved += _rewrite(f, dest, changes[f.name], moments, corr)
            elif f.suffix == '.safetensors':
                if clone:
                    _clone(f, dest)
                else:
                    dest.symlink_to(f.resolve(strict=True))
            elif f.is_dir():
                shutil.copytree(f, dest)
            else:
                shutil.copy2(f, dest)
        size = 0
        for name in set(wm.values()):
            shard = stage / name
            with shard.open('rb') as stream:
                size += shard.stat().st_size - 8 - int.from_bytes(stream.read(8), 'little')
        idx['metadata']['total_size'] = size
        (stage / INDEX).write_text(json.dumps(idx, indent=2))
        (stage / 'config.json').write_text(json.dumps(cfg, indent=2))
        recipe = dict(parent=src.name, format='MLX affine g64', weights_bytes=size,
                      method='calibrated-q4' if moments is not None else 'mlx-quantize',
                      rules={rx.pattern: b for rx, b in rules}, correlation=corr if moments is not None else None)
        (stage / 'quantization.json').write_text(json.dumps(recipe, indent=2))
        stage.rename(out)
    print(f'{out.name}: {sum(map(len, changes.values()))} modules, {len(changes)} shards, saved {saved/1e6:.1f} MB')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('rules', nargs='+', metavar='REGEX=BITS')
    parser.add_argument('--moments', type=Path)
    parser.add_argument('--correlation', type=float, default=0.55)
    parser.add_argument('--clone', action='store_true')
    args = parser.parse_args()
    rules = [(re.compile(rx), int(bits)) for rx, bits in (r.rsplit('=', 1) for r in args.rules)]
    moments = np.load(args.moments, allow_pickle=False) if args.moments else None
    build(args.source.resolve(strict=True), args.output.absolute(), rules, moments, args.correlation, args.clone)
