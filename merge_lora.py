# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Merge a LoRA adapter saved by train_dpo.py into its base checkpoint, so vLLM serves the result as a plain model.

    W_merged = W + (lora_alpha / r) * B @ A          (lora_alpha / sqrt(r) with use_rslora)

Only the safetensors shards that hold a LoRA-targeted weight are rewritten; every other file (the rest of the shards,
config.json, tokenizer-compat/, ...) is symlinked from the base snapshot. For Qwen4-35B-A3B-FP8 all targets are bf16
modules (attention, linear attention, shared expert), so the merge is exact in bf16 and the FP8 experts are untouched.

Usage:
    python merge_lora.py --base Qwen/Qwen4-35B-A3B-FP8 --adapter path/to/checkpoint-110 --out /content/merged/Qwen4-SecAlign-ckpt110
    python merge_lora.py ... --lora_alpha 4 --out ...    # half-strength adapter (trained with alpha 8)
"""

import argparse
import json
import os
import re
import shutil
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def base_snapshot(base):
    if os.path.isdir(base): return base
    from huggingface_hub import snapshot_download
    return snapshot_download(base)


def lora_deltas(adapter_dir, lora_alpha=None):
    """{module name as trained, e.g. 'model.layers.3.self_attn.q_proj': (A, B)} and the scale alpha/r.
    lora_alpha overrides the trained alpha: e.g. half of it applies half of the learned change (security vs. utility)."""
    cfg = json.load(open(os.path.join(adapter_dir, 'adapter_config.json')))
    if cfg.get('use_dora'): raise ValueError('DoRA adapters are not supported')
    if cfg.get('rank_pattern') or cfg.get('alpha_pattern'): raise ValueError('rank_pattern/alpha_pattern are not supported')
    r, alpha = cfg['r'], cfg['lora_alpha'] if lora_alpha is None else lora_alpha
    scale = alpha / (r ** 0.5) if cfg.get('use_rslora') else alpha / r
    tensors = load_file(os.path.join(adapter_dir, 'adapter_model.safetensors'))
    pairs = {}
    for key, value in tensors.items():
        m = re.fullmatch(r'base_model\.model\.(.+)\.lora_([AB])(?:\.default)?\.weight', key)
        if not m: raise ValueError(f'Unexpected tensor in the adapter: {key}')
        pairs.setdefault(m.group(1), {})[m.group(2)] = value
    for name, ab in pairs.items():
        if set(ab) != {'A', 'B'}: raise ValueError(f'{name}: lora_A or lora_B is missing')
    return {name: (ab['A'], ab['B']) for name, ab in pairs.items()}, scale, alpha, cfg


def checkpoint_key(module_name, weight_map):
    """Training loads Qwen4 as a text-only model: 'model.layers.N...' there is 'model.language_model.layers.N...' on disk."""
    for candidate in [module_name, re.sub(r'^model\.', 'model.language_model.', module_name)]:
        if candidate + '.weight' in weight_map: return candidate + '.weight'
    raise KeyError(f'No weight for LoRA module {module_name} in the base checkpoint')


def link_tree(src, dst, skip):
    for root, _, files in os.walk(src):
        rel = os.path.relpath(root, src)
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        for f in files:
            relf = os.path.normpath(os.path.join(rel, f))
            if relf in skip: continue
            target = os.path.join(dst, relf)
            if os.path.lexists(target): os.remove(target)
            source = os.path.realpath(os.path.join(root, f))
            try: os.symlink(source, target)
            except OSError: # e.g. Windows without symlink rights
                try: os.link(source, target)
                except OSError: shutil.copy2(source, target)


def main(args):
    t0 = time.time()
    deltas, scale, alpha, cfg = lora_deltas(args.adapter, getattr(args, 'lora_alpha', None))
    print(f'Adapter {args.adapter}: {len(deltas)} LoRA modules, r={cfg["r"]}, trained alpha={cfg["lora_alpha"]}, '
          f'merge alpha={alpha:g}, scale={scale:g}')

    base = base_snapshot(args.base)
    index_path = os.path.join(base, 'model.safetensors.index.json')
    weight_map = json.load(open(index_path))['weight_map']
    by_shard = {}
    for module_name, ab in deltas.items():
        key = checkpoint_key(module_name, weight_map)
        if key[:-len('weight')] + 'weight_scale_inv' in weight_map or key + '_scale' in weight_map:
            raise ValueError(f'{key} is quantized in the base checkpoint; merging into quantized weights is not supported')
        by_shard.setdefault(weight_map[key], {})[key] = ab

    tmp = args.out.rstrip('/') + '.tmp'
    if os.path.exists(tmp): shutil.rmtree(tmp)
    link_tree(base, tmp, skip=set(by_shard))
    changes = []
    for i, (shard, merges) in enumerate(sorted(by_shard.items())):
        with safe_open(os.path.join(base, shard), framework='pt') as f: metadata = f.metadata()
        tensors = load_file(os.path.join(base, shard))
        for key, (A, B) in merges.items():
            W = tensors[key]
            delta = scale * (B.float() @ A.float())
            if delta.shape != W.shape: raise ValueError(f'{key}: weight {tuple(W.shape)} vs LoRA delta {tuple(delta.shape)}')
            merged = (W.float() + delta).to(W.dtype)
            changes.append(((merged.float() - W.float()).norm() / W.float().norm()).item())
            tensors[key] = merged
        save_file(tensors, os.path.join(tmp, shard), metadata=metadata or {'format': 'pt'})
        print(f'  [{i + 1}/{len(by_shard)}] {shard}: {len(merges)} weights merged', flush=True)
        del tensors
    with open(os.path.join(tmp, 'merged_from.json'), 'w') as f:
        json.dump({'base': args.base, 'base_snapshot': base, 'adapter': os.path.abspath(args.adapter), 'trained_lora_alpha': cfg['lora_alpha'], 'lora_alpha': alpha, 'scale': scale,
                   'modules': len(deltas), 'rewritten_shards': sorted(by_shard),
                   'mean_relative_change': sum(changes) / len(changes), 'max_relative_change': max(changes)}, f, indent=2)
    if os.path.exists(args.out): shutil.rmtree(args.out)
    os.rename(tmp, args.out)
    print(f'Merged model: {args.out} ({len(by_shard)} shards rewritten, rest linked to {base}; '
          f'relative weight change mean {sum(changes) / len(changes):.2e}, max {max(changes):.2e}; {time.time() - t0:.0f}s)')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base', default='Qwen/Qwen4-35B-A3B-FP8', help='Hugging Face repo id or local directory of the base checkpoint')
    p.add_argument('--adapter', required=True, help='A checkpoint-N/ or adapter_final/ folder written by train_dpo.py')
    p.add_argument('--lora_alpha', type=float, default=None,
                   help='Alpha to merge with (default: the trained one). Lower = weaker adapter: more utility, less security')
    p.add_argument('--out', required=True, help='Output directory (no "_" in the path)')
    args = p.parse_args()
    if '_' in args.out: p.error(f'--out must not contain "_": the test scripts read "<model>_<adapter>" as a LoRA path ({args.out})')
    main(args)
