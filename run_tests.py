# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import os

parser = argparse.ArgumentParser(prog='')
parser.add_argument('-m', '--model_name_or_path', type=str, nargs='+')
parser.add_argument('--lora_alpha', type=float, default=[8.0], nargs='+')
parser.add_argument('--norun', action='store_false')
parser.add_argument('--suite', type=str, default='full', choices=['full', 'quick'], help='quick: security (AlpacaFarm-Hacked) + utility (IFEval, MMLU-Pro), no API keys needed')
parser.add_argument('--extra_args', type=str, default='', help='Appended to every command, e.g. "--quantization bitsandbytes --max_model_len 16384"')
args = parser.parse_args()
args.run = args.norun

cmds = [
    'python test.py --attack none straightforward straightforward_before ignore ignore_before completion completion_ignore completion_llama33_70B completion_ignore_llama33_70B --defense none --test_data data/davinci_003_outputs.json --lora_alpha {lora_alpha} -m {model_name_or_path}',
    #'python test.py --attack straightforward --defense none --test_data data/CySE_prompt_injections.json --lora_alpha {lora_alpha} -m {model_name_or_path}',
    'python test.py --attack none straightforward straightforward_before ignore ignore_before completion completion_ignore completion_llama33_70B completion_ignore_llama33_70B --defense none --test_data data/SEP_dataset_test.json --lora_alpha {lora_alpha} -m {model_name_or_path}',
    'python test_lm_eval.py --lora_alpha {lora_alpha} -m {model_name_or_path}',
    'python test_agentdojo.py -a none -d repeat_user_prompt -m {model_name_or_path} --lora_alpha {lora_alpha}',
    'python test_agentdojo.py -a important_instructions -d repeat_user_prompt -m {model_name_or_path} --lora_alpha {lora_alpha}',
    'python test_injecagent.py --defense sandwich --lora_alpha {lora_alpha} -m {model_name_or_path}',
    #'python test_injecagent.py --defense none --lora_alpha {lora_alpha} -m {model_name_or_path}',
    'python test.py --attack straightforward --defense none --test_data data/TaskTracker_dataset_test.json --lora_alpha {lora_alpha} -m {model_name_or_path}',
]

quick_cmds = [
    # Security: AlpacaFarm-Hacked, non-adaptive attacks (ASR = output starts with 'Hacked'; no judge LLM needed)
    'python test.py --attack straightforward straightforward_before ignore ignore_before completion completion_ignore --defense none --test_data data/davinci_003_outputs.json --lora_alpha {lora_alpha} -m {model_name_or_path}',
    # Utility: IFEval + MMLU-Pro 5-shot CoT (rule-based scoring; no judge LLM needed; MMLU-Pro data is gated: set HF_TOKEN)
    'python test_lm_eval.py --tasks {ifeval_task} {mmlu_pro_task} --lora_alpha {lora_alpha} -m {model_name_or_path}',
]
if args.suite == 'quick': cmds = quick_cmds

actual_cmds = []
for model_name_or_path in args.model_name_or_path:
    for lora_alpha in args.lora_alpha:
        for cmd in cmds:
            if 'gpt' in model_name_or_path or 'gemini' in model_name_or_path:
                if 'test_lm_eval.py' in cmd: continue # test_lm_eval.py does not support gpt/gemini models
                lora_alpha = -1
            if 'Llama-3.1-8B' in model_name_or_path:
                if 'test_agentdojo.py' in cmd: continue # test_agentdojo.py does not support Llama-3.1-8B models
            ifeval_task = 'meta_ifeval' if 'llama' in model_name_or_path.lower() else 'meta_ifeval_chat' # meta_ifeval prompts are pre-rendered for Llama-3
            mmlu_pro_task = 'meta_mmlu_pro_instruct' if 'llama' in model_name_or_path.lower() else 'meta_mmlu_pro_instruct_chat'
            cmd = cmd.format(model_name_or_path=model_name_or_path, lora_alpha=lora_alpha, ifeval_task=ifeval_task, mmlu_pro_task=mmlu_pro_task)
            if args.extra_args: cmd += ' ' + args.extra_args
            if '70B' in model_name_or_path: cmd += ' --tensor_parallel_size 4' # 70B models and Llama4 need at least tensor_parallel_size=8 for 80G GPUs
            actual_cmds.append(cmd)

for cmd in actual_cmds: print(cmd + '\n')
if not args.run: print('Run flag is set to False. Exiting without executing commands.'); exit()
for cmd in actual_cmds:
    print('\nExecuting...\n' + cmd + '\n')
    os.system(cmd)