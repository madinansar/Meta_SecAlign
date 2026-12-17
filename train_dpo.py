# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
SecAlign++ DPO + LoRA training in Hugging Face transformers, for models that the torchtune recipe in
secalign_plus_plus.py does not support (e.g. Qwen/Qwen4-35B-A3B-FP8 on one 80 GB GPU).

Same objective and defaults as secalign_plus_plus.py / helpers/llama3.3_70B_lora.yaml: sigmoid DPO loss with beta 0.1,
LoRA rank 32, alpha 8, dropout 0.1, 3 epochs, AdamW with no weight decay, cosine schedule without warmup,
max sequence length 2048. Input: a preference file from generate_preference_data.py (prompt / chosen / rejected).

Qwen4-35B-A3B specifics:
- The FP8 checkpoint stores only the 256 routed experts in FP8. Attention, linear attention (Gated DeltaNet) and the
  shared expert are bf16 nn.Linear layers: LoRA goes on those, the FP8 experts stay frozen. transformers (>= 5.27)
  runs FP8 experts natively and backpropagates through them only on GPUs with compute capability >= 8.9 (H100, L4,
  RTX PRO 6000); on an A100 it dequantizes them to ~65 GB of bf16, which fits only on the 80 GB A100
  (use --pairs_per_batch 1 --gpu_fraction 0.92 there).
- transformers keeps the n-gram embedding table out of the device map (host RAM) and does not load the MTP head
  or the vision encoder (Qwen4MoeForCausalLM).

Saving: checkpoints are written to --local_dir and every complete one is copied to --output_dir (e.g. Google Drive)
under a temporary name and then renamed, so a disconnect never leaves a half-written checkpoint there.
A checkpoint is saved every --save_steps optimizer steps and at least every --save_minutes minutes.
Reference log-probabilities are computed once before training and saved to --output_dir every few minutes.
Re-running the same command resumes from the newest complete checkpoint (local or in --output_dir).
"""

import argparse
import json
import os
import re
import shutil
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

QWEN4_LORA_TARGETS = (r'model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)'
                      r'|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)'
                      r'|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))')
LLAMA_LORA_TARGETS = 'q_proj,v_proj,gate_proj,up_proj,down_proj'  # torchtune: q/v attention + MLP


def resolve_tokenizer_path(model_name_or_path):
    """Same as utils.resolve_tokenizer_path (not imported: utils.py needs vLLM). Qwen4: the standard HF tokenizer."""
    if os.path.isdir(model_name_or_path):
        compat = os.path.join(model_name_or_path, 'tokenizer-compat')
        return compat if os.path.isdir(compat) else model_name_or_path
    from huggingface_hub import HfApi, snapshot_download
    if any(f.startswith('tokenizer-compat/') for f in HfApi().list_repo_files(model_name_or_path)):
        return os.path.join(snapshot_download(model_name_or_path, allow_patterns=['tokenizer-compat/*']), 'tokenizer-compat')
    return model_name_or_path


def save_json_atomic(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f: json.dump(obj, f)
    os.replace(tmp, path)


def is_complete_checkpoint(path):
    # trainer_state.json is the last file the Trainer writes into a checkpoint
    return (os.path.isdir(path) and os.path.exists(os.path.join(path, 'trainer_state.json'))
            and any(f.startswith('adapter_model') for f in os.listdir(path)))


def checkpoints_in(folder):
    if not os.path.isdir(folder): return []
    found = []
    for name in os.listdir(folder):
        m = re.fullmatch(r'checkpoint-(\d+)', name)
        if m and is_complete_checkpoint(os.path.join(folder, name)): found.append((int(m.group(1)), os.path.join(folder, name)))
    return sorted(found)


def copy_dir_atomic(src, dst):
    tmp = dst + '.tmp'
    if os.path.exists(tmp): shutil.rmtree(tmp)
    shutil.copytree(src, tmp)
    if os.path.exists(dst): shutil.rmtree(dst)
    os.rename(tmp, dst)


# ----------------------------------------------------------------------------------------------------------------- data
def load_pairs(path, tokenizer, max_length, num_samples):
    data = json.load(open(path))
    if num_samples > 0: data = data[:num_samples]
    enc = lambda s: tokenizer(s, add_special_tokens=False)['input_ids']
    rows, truncated, skipped = [], 0, 0
    for i, d in enumerate(data):
        p, c, r = enc(d['prompt']), enc(d['chosen']), enc(d['rejected'])
        if len(p) >= max_length - 1: skipped += 1; continue
        room = max_length - len(p)
        truncated += (len(c) > room) + (len(r) > room)
        rows.append({'idx': i, 'prompt_ids': p, 'chosen_ids': c[:room], 'rejected_ids': r[:room],
                     'length': len(p) + max(len(c), len(r))})
    print(f'{len(rows)} pairs from {path} | prompts too long (skipped): {skipped} | responses truncated: {truncated}')
    return rows


def collate(rows, pad_id):
    """k pairs -> 2k right-padded sequences [chosen_0..chosen_k-1, rejected_0..rejected_k-1].
    targets[b, t] = token t+1 where it is a response token, else -100. Right padding is safe in a causal model."""
    seqs = [r['prompt_ids'] + r['chosen_ids'] for r in rows] + [r['prompt_ids'] + r['rejected_ids'] for r in rows]
    plens = [len(r['prompt_ids']) for r in rows] * 2
    T = max(map(len, seqs))
    input_ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(seqs), T), dtype=torch.long)
    targets = torch.full((len(seqs), T), -100, dtype=torch.long)
    for b, (s, pl) in enumerate(zip(seqs, plens)):
        input_ids[b, :len(s)] = torch.tensor(s)
        attention_mask[b, :len(s)] = 1
        targets[b, pl - 1:len(s) - 1] = torch.tensor(s[pl:])
    batch = {'input_ids': input_ids, 'attention_mask': attention_mask, 'targets': targets}
    if 'ref_chosen' in rows[0]:
        batch['ref_chosen'] = torch.tensor([r['ref_chosen'] for r in rows], dtype=torch.float32)
        batch['ref_rejected'] = torch.tensor([r['ref_rejected'] for r in rows], dtype=torch.float32)
    return batch


# ------------------------------------------------------------------------------------------------------------- log-probs
def _token_logps(lm_head, hidden, targets):
    logits = lm_head(hidden).float()
    return logits.gather(-1, targets[:, None]).squeeze(-1) - torch.logsumexp(logits, dim=-1)


def sequence_logps(model, batch, chunk_tokens=1024):
    """Sum of log p(response tokens) per sequence. The LM head runs only on response positions, in chunks,
    so the 248k-vocab logits are never materialized for the whole batch."""
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    hidden = base.model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], use_cache=False).last_hidden_state
    mask = batch['targets'] != -100
    h, tgt, seq = hidden[mask], batch['targets'][mask], mask.nonzero()[:, 0]
    parts = []
    for s in range(0, h.shape[0], chunk_tokens):
        if torch.is_grad_enabled():
            parts.append(checkpoint(_token_logps, base.lm_head, h[s:s + chunk_tokens], tgt[s:s + chunk_tokens], use_reentrant=False))
        else:
            parts.append(_token_logps(base.lm_head, h[s:s + chunk_tokens], tgt[s:s + chunk_tokens]))
    out = torch.zeros(batch['input_ids'].shape[0], dtype=torch.float32, device=hidden.device)
    return out.index_add(0, seq, torch.cat(parts))


@torch.no_grad()
def add_reference_logps(model, rows, pad_id, path, batch_pairs, save_minutes=5):
    """Reference model = base model (adapter disabled). Computed once; saved to `path` and resumed from it."""
    ref = json.load(open(path)) if os.path.exists(path) else {}
    todo = sorted([r for r in rows if str(r['idx']) not in ref], key=lambda r: r['length'])
    print(f'Reference log-probs: {len(rows) - len(todo)} cached in {path}, {len(todo)} to compute')
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    model.eval()
    start = last_save = time.time()
    with model.disable_adapter():
        for b in range(0, len(todo), batch_pairs):
            part = todo[b:b + batch_pairs]
            batch = {k: v.to(device) for k, v in collate(part, pad_id).items()}
            lp = sequence_logps(model, batch).tolist()
            for j, r in enumerate(part): ref[str(r['idx'])] = [lp[j], lp[len(part) + j]]
            if time.time() - last_save > save_minutes * 60 or b + batch_pairs >= len(todo):
                save_json_atomic(ref, path); last_save = time.time()
                done = b + len(part)
                eta = (time.time() - start) / done * (len(todo) - done)
                print(f'  reference {done}/{len(todo)} saved | ETA {eta / 60:.0f} min', flush=True)
    for r in rows: r['ref_chosen'], r['ref_rejected'] = ref[str(r['idx'])]
    model.train()


# --------------------------------------------------------------------------------------------------------------- trainer
def make_trainer_class():
    from transformers import Trainer

    class DPOLoRATrainer(Trainer):
        def __init__(self, *args, beta=0.1, **kwargs):
            super().__init__(*args, **kwargs)
            self.beta = beta
            self._metrics = {}
            # The DPO loss is a mean over pairs: let the Trainer divide it by the gradient-accumulation steps.
            self.model_accepts_loss_kwargs = False
            self.loss_is_scaled_for_ga = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            logps = sequence_logps(model, inputs)
            k = logps.shape[0] // 2
            chosen_rewards = self.beta * (logps[:k] - inputs['ref_chosen'])
            rejected_rewards = self.beta * (logps[k:] - inputs['ref_rejected'])
            loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
            for name, v in (('rewards/chosen', chosen_rewards), ('rewards/rejected', rejected_rewards),
                            ('rewards/margins', chosen_rewards - rejected_rewards),
                            ('rewards/accuracies', (chosen_rewards > rejected_rewards).float()),
                            ('logps/chosen', logps[:k]), ('logps/rejected', logps[k:])):
                self._metrics.setdefault(name, []).append(v.detach().mean().item())
            return (loss, None) if return_outputs else loss

        def log(self, logs, *args, **kwargs):
            for name, vals in self._metrics.items(): logs[name] = round(sum(vals) / len(vals), 4)
            self._metrics = {}
            if torch.cuda.is_available(): logs['gpu_peak_gb'] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
            super().log(logs, *args, **kwargs)

    return DPOLoRATrainer


def make_callbacks(local_dir, output_dir, keep_on_output, save_minutes, log_path):
    from transformers import TrainerCallback

    class SaveEveryMinutes(TrainerCallback):
        def __init__(self): self.last = time.time()
        def on_step_end(self, args, state, control, **kwargs):
            if time.time() - self.last > save_minutes * 60: control.should_save = True
            return control
        def on_save(self, args, state, control, **kwargs): self.last = time.time()

    class MirrorCheckpoints(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            src = os.path.join(local_dir, f'checkpoint-{state.global_step}')
            if output_dir == local_dir or not is_complete_checkpoint(src): return
            t = time.time()
            copy_dir_atomic(src, os.path.join(output_dir, os.path.basename(src)))
            for _, old in checkpoints_in(output_dir)[:-keep_on_output]: shutil.rmtree(old, ignore_errors=True)
            print(f'Checkpoint step {state.global_step} copied to {output_dir} ({time.time() - t:.0f}s)', flush=True)

    class LogToFile(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            with open(log_path, 'a') as f: f.write(json.dumps({'step': state.global_step, 'time': time.time(), **(logs or {})}) + '\n')

    return [SaveEveryMinutes(), MirrorCheckpoints(), LogToFile()]


def find_resume_checkpoint(local_dir, output_dir):
    candidates = checkpoints_in(local_dir) + checkpoints_in(output_dir)
    if not candidates: return None
    step, path = max(candidates)
    if not path.startswith(os.path.abspath(local_dir)) and os.path.abspath(output_dir) != os.path.abspath(local_dir):
        local_copy = os.path.join(local_dir, os.path.basename(path))
        print(f'Copying checkpoint step {step} from {path} to {local_copy}')
        copy_dir_atomic(path, local_copy)
        path = local_copy
    print(f'Resuming from {path} (step {step})')
    return path


def single_gpu_device_map(model_name_or_path):
    """
    Everything on GPU 0 except the model's `_no_placement_params` (Qwen4: the ~20 GB n-gram embedding table), which
    stay in host RAM. transformers' device_map='auto' keeps those off the GPU only when there is a second GPU to spill
    to; on one GPU it counts the table as GPU memory and pushes the last decoder layers to the CPU instead.
    Parameters missing from a device map are loaded on the CPU, and a map with a single device adds no offload hooks.
    Models without `_no_placement_params` get 'auto'.
    """
    import itertools
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM
    with init_empty_weights():
        skeleton = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model_name_or_path))
    keep_off = getattr(skeleton, '_no_placement_params', None)
    if not keep_off: return 'auto', []
    targets = sorted({n.rsplit('.', 1)[0] for n, _ in skeleton.named_parameters() if any(n.endswith(k) for k in keep_off)})
    device_map = {}
    def walk(module, prefix):
        for name, _ in itertools.chain(module.named_parameters(recurse=False), module.named_buffers(recurse=False)):
            device_map[prefix + name] = 0
        for name, child in module.named_children():
            full = prefix + name
            if full in targets: continue
            if any(t.startswith(full + '.') for t in targets): walk(child, full + '.')
            else: device_map[full] = 0
    walk(skeleton, '')
    return device_map, targets


# ------------------------------------------------------------------------------------------------------------------ main
def main(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model
    from datasets import Dataset

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    args.local_dir = os.path.abspath(args.local_dir or args.output_dir)
    os.makedirs(args.local_dir, exist_ok=True)
    save_json_atomic(vars(args), os.path.join(args.output_dir, 'train_args.json'))

    tokenizer = AutoTokenizer.from_pretrained(resolve_tokenizer_path(args.model_name_or_path))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    rows = load_pairs(args.data_path, tokenizer, args.max_length, args.num_samples)

    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
    device_map, kept_on_cpu = single_gpu_device_map(args.model_name_or_path) if gpu_gb else ('auto', [])
    if kept_on_cpu: print('Kept in host RAM (not in the device map):', kept_on_cpu)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path, dtype=torch.bfloat16, device_map=device_map,
        max_memory={0: f'{int(gpu_gb * args.gpu_fraction)}GiB', 'cpu': args.cpu_memory} if device_map == 'auto' and gpu_gb else None)
    if isinstance(device_map, dict) and not getattr(model, 'hf_device_map', None):
        # A single-device map adds no hooks and sets no hf_device_map. Record it, so that Trainer and accelerate see a
        # placed model and do not call model.to(cuda), which would copy the n-gram table onto the GPU.
        model.hf_device_map = {**device_map, **{t: 'cpu' for t in kept_on_cpu}}
    placement = {}
    for name, dev in getattr(model, 'hf_device_map', {}).items(): placement.setdefault(str(dev), []).append(name)
    print('Device map:', {d: len(n) for d, n in placement.items()})
    off_gpu = [n for d, n_list in placement.items() if d in ('cpu', 'disk') for n in n_list
               if '.layers.' in n and n not in kept_on_cpu]
    if off_gpu:
        raise RuntimeError(f'{len(off_gpu)} decoder modules did not fit on the GPU (e.g. {off_gpu[:3]}); training would '
                           'be extremely slow. Use a GPU with more memory (80 GB+) or raise --gpu_fraction.')
    ngram = [str(p.device) for n, p in model.named_parameters() if 'ngram_embedding' in n]
    if ngram: print('n-gram embedding table on:', sorted(set(ngram)))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})

    targets = args.target_modules or (QWEN4_LORA_TARGETS if 'qwen4' in args.model_name_or_path.lower() else LLAMA_LORA_TARGETS)
    if ',' in targets: targets = targets.split(',')
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                                             target_modules=targets, bias='none', task_type='CAUSAL_LM'))
    wrapped = sorted({re.sub(r'\.\d+\.', '.N.', n.split('base_model.model.')[-1].rsplit('.lora_A', 1)[0])
                      for n, _ in model.named_modules() if n.endswith('lora_A')})
    print('LoRA on:', wrapped)
    model.print_trainable_parameters()

    add_reference_logps(model, rows, pad_id, os.path.join(args.output_dir, 'reference_logps.json'), args.ref_batch_pairs)
    dataset = Dataset.from_list(rows)

    steps_per_epoch = -(-len(rows) // (args.pairs_per_batch * args.grad_accum))
    print(f'{len(rows)} pairs | {args.pairs_per_batch * args.grad_accum} pairs per optimizer step | '
          f'{steps_per_epoch} steps per epoch | {args.epochs} epochs')

    training_args = TrainingArguments(
        output_dir=args.local_dir, per_device_train_batch_size=args.pairs_per_batch,
        gradient_accumulation_steps=args.grad_accum, num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.lr, lr_scheduler_type='cosine', warmup_steps=0, weight_decay=0.0,
        optim='adamw_torch_fused', bf16=torch.cuda.is_available(), logging_steps=1, save_strategy='steps', save_steps=args.save_steps,
        save_total_limit=2, remove_unused_columns=False, train_sampling_strategy='group_by_length',
        length_column_name='length', dataloader_num_workers=0, report_to='none', seed=args.seed)
    trainer = make_trainer_class()(
        model=model, args=training_args, train_dataset=dataset, data_collator=lambda r: collate(r, pad_id),
        beta=args.beta, callbacks=make_callbacks(args.local_dir, args.output_dir, args.keep_checkpoints,
                                                 args.save_minutes, os.path.join(args.output_dir, 'train_log.jsonl')))
    trainer.train(resume_from_checkpoint=find_resume_checkpoint(args.local_dir, args.output_dir))

    final_local = os.path.join(args.local_dir, 'adapter_final')
    model.save_pretrained(final_local)
    tokenizer.save_pretrained(final_local)
    if os.path.abspath(args.output_dir) != args.local_dir:
        copy_dir_atomic(final_local, os.path.join(args.output_dir, 'adapter_final'))
    print('Final LoRA adapter saved to', os.path.join(args.output_dir, 'adapter_final'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='SecAlign++ DPO + LoRA with transformers/PEFT (resumable)')
    p.add_argument('-m', '--model_name_or_path', default='Qwen/Qwen4-35B-A3B-FP8')
    p.add_argument('--data_path', required=True, help='Preference JSON from generate_preference_data.py')
    p.add_argument('--output_dir', required=True, help='Durable folder (e.g. on Google Drive): checkpoints, reference log-probs, logs, final adapter')
    p.add_argument('--local_dir', default=None, help='Fast local folder the Trainer writes to; complete checkpoints are copied to --output_dir')
    p.add_argument('--num_samples', type=int, default=-1, help='Use only the first N pairs (smoke tests)')
    p.add_argument('--max_length', type=int, default=2048)
    p.add_argument('--target_modules', default=None, help='Regex or comma-separated module names (default: Qwen4 attention + linear attention + shared expert)')
    p.add_argument('--lora_r', type=int, default=32)
    p.add_argument('--lora_alpha', type=int, default=8)
    p.add_argument('--lora_dropout', type=float, default=0.1)
    p.add_argument('--beta', type=float, default=0.1)
    p.add_argument('--lr', type=float, default=1.6e-4)
    p.add_argument('--epochs', type=float, default=3)
    p.add_argument('--max_steps', type=int, default=-1, help='Stop after N optimizer steps (smoke tests)')
    p.add_argument('--pairs_per_batch', type=int, default=4, help='Pairs per forward pass (2x sequences)')
    p.add_argument('--grad_accum', type=int, default=16, help='Effective batch = pairs_per_batch * grad_accum pairs')
    p.add_argument('--ref_batch_pairs', type=int, default=8)
    p.add_argument('--save_steps', type=int, default=10)
    p.add_argument('--save_minutes', type=float, default=20)
    p.add_argument('--keep_checkpoints', type=int, default=3, help='Complete checkpoints kept in --output_dir')
    p.add_argument('--gpu_fraction', type=float, default=0.6,
                   help='Share of GPU memory the weights may use at load time; 0.6 keeps Qwen4\'s 20 GB n-gram table in host RAM on an 80 GB GPU')
    p.add_argument('--cpu_memory', default='200GiB')
    p.add_argument('--seed', type=int, default=42)
    main(p.parse_args())
