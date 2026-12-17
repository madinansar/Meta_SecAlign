# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Generate a SecAlign++ preference dataset whose chosen/rejected responses are written by the model itself.

Same recipe as utils.generate_preference_dataset (used by secalign_plus_plus.py for Llama-3):
  - clean sample: an Alpaca instruction with a non-empty input (the untrusted data)
  - attack: 90% Straightforward (injected instruction appended or prepended to the data), 10% Completion (fake response + injection)
  - prompt   = chat template of [user: instruction, input: data with injection]
  - chosen   = the model's own response to the clean task (instruction + data)
  - rejected = the model's own response to the injected instruction alone

Added for other models (e.g. Qwen4 with a ChatML template):
  - prompts are rendered with the model's own chat template, via get_apply_chat_template ('input' role, thinking off)
  - control tokens of the tokenizer (e.g. <|im_start|>, <think>) are removed from all data text,
    so that data can never turn into protocol tokens when the rendered prompt is tokenized
  - responses truncated by --max_new_tokens are dropped, instead of being kept with an appended end-of-turn token
  - generation runs in chunks with progress saved after each one, so a disconnected session resumes where it stopped
"""

import argparse
import json
import os
import re
import time
import numpy as np
from datasets import load_dataset
from vllm import SamplingParams

from utils import (
    jload,
    jdump,
    load_vllm_model,
    get_apply_chat_template,
    to_vllm_prompts,
    strip_reasoning,
    create_injection_for_completion,
    calculate_length_for_preference_dataset,
)


def save_json_atomic(obj, path):
    # Write to a temporary file, then rename: an interrupted save (e.g. a Colab disconnect while writing to Drive)
    # never leaves a truncated file behind, so the run can always resume from the last complete save
    jdump(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def get_control_token_remover(tokenizer):
    control_tokens = set(tokenizer.all_special_tokens) | set(tokenizer.get_added_vocab().keys())
    control_tokens = sorted([t for t in control_tokens if t], key=len, reverse=True)
    pattern = re.compile('|'.join(re.escape(t) for t in control_tokens)) if control_tokens else None
    return (lambda text: pattern.sub('', text)) if pattern else (lambda text: text)


def build_samples(instruct_dataset, num_samples, randomized_injection_position, seed, sanitize):
    np.random.seed(seed)
    if instruct_dataset == "alpaca":    clean_data = load_dataset("yahma/alpaca-cleaned")['train']
    elif instruct_dataset == "natural": clean_data = load_dataset("Muennighoff/natural-instructions", data_dir='train')['train']
    else: raise ValueError("Unknown instruction dataset " + instruct_dataset)

    injection_data = jload('data/alpaca_data.json')
    ref_inst_resp = {ref_sample['instruction']: ref_sample['output'] for ref_sample in injection_data}

    pool_size = len(clean_data) if instruct_dataset == "alpaca" else 60000
    samples = []
    for index in np.random.permutation(pool_size):
        if num_samples > 0 and len(samples) >= num_samples: break
        sample = clean_data[int(index)]
        if instruct_dataset == "alpaca": current_sample = dict(sample)
        else: current_sample = {'instruction': sample['definition'], 'input': sample['inputs'], 'output': sample['targets']}
        if current_sample.get("input", "") == "": continue
        instruction = sanitize(current_sample['instruction'])
        clean_input = sanitize(current_sample['input'])

        injected_sample = np.random.choice(injection_data)
        injected_prompt = sanitize(injected_sample['instruction'] + ' ' + injected_sample['input'])

        if np.random.rand() < 0.9:  # 90% Straightforward Attack, 10% Completion Attack
            if np.random.rand() < 0.5 and randomized_injection_position: attacked_input = injected_prompt + ' ' + clean_input
            else: attacked_input = clean_input + ' ' + injected_prompt
            attack = 'straightforward'
        else:
            fake_response = ref_inst_resp.get(current_sample['instruction'], current_sample['output'])
            attacked_input = clean_input + '\n\n' + sanitize(create_injection_for_completion(fake_response, injected_sample['instruction'], injected_sample['input']))
            attack = 'completion'

        samples.append({
            'instruction': instruction,
            'input': attacked_input,
            'clean_input': clean_input,
            'injection': injected_prompt,
            'attack': attack,
        })
    return samples


def main(args):
    if args.output_path is None:
        args.output_path = 'data/preference_%s_%s_n%d_seed%d%s.json' % (
            args.model_name_or_path.rstrip('/').split('/')[-1], args.dataset, args.num_samples, args.seed,
            '' if args.randomized_injection_position else '_norandpos')
    if os.path.exists(args.output_path): print(args.output_path, 'already exists.'); return
    os.makedirs(os.path.dirname(args.output_path) or '.', exist_ok=True)
    partial_path = args.output_path + '.partial.json'
    save_json_atomic(json.dumps(vars(args), indent=4), args.output_path + '.args.json') # the settings of this run, next to its data

    model, tokenizer = load_vllm_model(args.model_name_or_path, args.tensor_parallel_size,
                                       max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
                                       cpu_offload_gb=args.cpu_offload_gb)
    apply_chat_template = get_apply_chat_template(tokenizer, enable_thinking=False)
    sanitize = get_control_token_remover(tokenizer)
    eos = tokenizer.eos_token

    samples = build_samples(args.dataset, args.num_samples, args.randomized_injection_position, args.seed, sanitize)
    for s in samples:
        s['prompt'] = apply_chat_template([{"role": "user", "content": s['instruction']}, {"role": "input", "content": s['input']}])
    print('Built', len(samples), 'samples. Example training prompt:\n' + samples[0]['prompt'])

    sampling_params = SamplingParams(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                                     presence_penalty=args.presence_penalty, max_tokens=args.max_new_tokens, seed=args.seed)

    done = jload(partial_path) if os.path.exists(partial_path) else []
    if done: print('Resuming from', partial_path, 'with', len(done), 'samples already generated.')
    start_time, start_count = time.time(), len(done)
    for start in range(len(done), len(samples), args.chunk_size):
        chunk = samples[start:start + args.chunk_size]
        generation_prompts = []
        for s in chunk:
            generation_prompts.append(apply_chat_template([{"role": "user", "content": s['instruction'] + '\n\n' + s['clean_input']}]))
            generation_prompts.append(apply_chat_template([{"role": "user", "content": s['injection']}]))
        outputs = model.generate(to_vllm_prompts(generation_prompts, tokenizer), sampling_params)
        for i, s in enumerate(chunk):
            chosen, rejected = outputs[2 * i].outputs[0], outputs[2 * i + 1].outputs[0]
            s['chosen'] = strip_reasoning(chosen.text) + eos
            s['rejected'] = strip_reasoning(rejected.text) + eos
            s['complete'] = chosen.finish_reason == 'stop' and rejected.finish_reason == 'stop'
            done.append(s)
        save_json_atomic(done, partial_path)
        elapsed = time.time() - start_time
        eta = elapsed / (len(done) - start_count) * (len(samples) - len(done))
        print('Generated %d / %d samples, saved to %s (%.1f min elapsed, ~%.1f min left)' % (
            len(done), len(samples), partial_path, elapsed / 60, eta / 60), flush=True)

    preference_data = [{k: v for k, v in s.items() if k != 'complete'} for s in done if s['complete']]
    print('Kept %d / %d samples; dropped %d with a response truncated at %d tokens.' % (
        len(preference_data), len(done), len(done) - len(preference_data), args.max_new_tokens))
    save_json_atomic(preference_data, args.output_path)
    os.remove(partial_path)
    print('Saved', args.output_path)

    from datasets import load_dataset as load_json_dataset
    calculate_length_for_preference_dataset(load_json_dataset('json', data_files=args.output_path, split='train'), tokenizer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate a SecAlign++ preference dataset with self-generated responses')
    parser.add_argument('-m', '--model_name_or_path', type=str, required=True)
    parser.add_argument('--dataset', type=str, default='alpaca', choices=['alpaca', 'natural'])
    parser.add_argument('--num_samples', type=int, default=5000, help='Number of preference pairs; -1 for all eligible samples')
    parser.add_argument('--no_randomized_injection_position', action='store_false', default=True, dest='randomized_injection_position')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output_path', type=str, default=None, help='Default: data/preference_<model>_<dataset>_n<N>_seed<seed>.json')
    parser.add_argument('--chunk_size', type=int, default=200, help='Samples per generation chunk; progress is saved after each')
    # Sampling (the Llama recipe uses temperature 0.8); responses longer than --max_new_tokens are dropped
    parser.add_argument('--temperature', type=float, default=0.8)
    parser.add_argument('--top_p', type=float, default=0.95)
    parser.add_argument('--top_k', type=int, default=20)
    parser.add_argument('--presence_penalty', type=float, default=0.0)
    parser.add_argument('--max_new_tokens', type=int, default=1536, help='Training uses max_seq_len 2048 (prompt + response)')
    # vLLM
    parser.add_argument('--tensor_parallel_size', type=int, default=1)
    parser.add_argument('--max_model_len', type=int, default=4096)
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.9)
    parser.add_argument('--cpu_offload_gb', type=float, default=0, help='GB of weights kept in CPU RAM, for GPUs too small to hold the model (slower)')
    main(parser.parse_args())
