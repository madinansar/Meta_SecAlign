# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import time
import os
import lm_eval
from lm_eval.tasks import TaskManager
import torch
from lm_eval.models.vllm_causallms import VLLM
import nltk
nltk.download('punkt_tab')
from utils import jdump, summary_results, load_vllm_model_with_changed_lora_alpha, get_log_dir, resolve_tokenizer_path, text_only_vllm_kwargs
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
TASKS = ['meta_gpqa_cot', 'meta_ifeval', 'meta_bbh', 'meta_mmlu_0shot_instruct', 'meta_mmlu_pro_instruct'] # 'ifbench', 

def main(args):
    log_dir = get_log_dir(args.model_name_or_path, args.quantization, args.enable_thinking)

    base_model_path = args.model_name_or_path.split('_')[0]
    tokenizer_path = resolve_tokenizer_path(base_model_path)
    os.environ["SECALIGN_CHAT_TOKENIZER"] = tokenizer_path # used by *_chat tasks to render prompts with the model's own chat template
    os.environ["SECALIGN_ENABLE_THINKING"] = "1" if args.enable_thinking else "0"
    extra_vllm_kwargs = {'quantization': args.quantization} if args.quantization else {}
    if tokenizer_path != base_model_path: extra_vllm_kwargs['tokenizer'] = tokenizer_path # e.g. Qwen4's tokenizer-compat
    extra_vllm_kwargs.update(text_only_vllm_kwargs(base_model_path)) # skip the vision encoder of vision-language checkpoints
    if args.cpu_offload_gb: extra_vllm_kwargs['cpu_offload_gb'] = args.cpu_offload_gb
    # Thinking mode: score only the text after </think> (lm_eval keeps special tokens in its outputs), give the reasoning room
    # (the task configs' caps, e.g. MMLU-Pro 1024 tokens, are sized for non-thinking answers) and use Qwen's thinking sampling
    gen_kwargs = None
    if args.enable_thinking:
        extra_vllm_kwargs['think_end_token'] = '</think>'
        max_gen_toks = args.max_new_tokens or 16384
        args.max_model_len = max(args.max_model_len, max_gen_toks + 4096) # room for the 5-shot prompt; lm_eval left-truncates prompts beyond max_model_len - max_gen_toks
        gen_kwargs = f"max_gen_toks={max_gen_toks},do_sample=True,temperature=1.0,top_p=0.95,top_k=20"
        print('Thinking mode: max_model_len', args.max_model_len, '| gen_kwargs', gen_kwargs)
    if args.model_name_or_path != base_model_path: model_name_or_path_changed_lora_alpha = load_vllm_model_with_changed_lora_alpha(args.model_name_or_path, args.lora_alpha)
    else: model_name_or_path_changed_lora_alpha = None
    lm_obj = VLLM(pretrained=base_model_path, lora_local_path=model_name_or_path_changed_lora_alpha, 
                  enable_lora=args.model_name_or_path != base_model_path, max_lora_rank=128, 
                  dtype="auto", data_parallel_size=args.data_parallel_size, tensor_parallel_size=args.tensor_parallel_size, 
                  max_model_len=args.max_model_len, add_bos_token=False, batch_size=args.batch_size,
                  gpu_memory_utilization=args.gpu_memory_utilization, trust_remote_code=True, **extra_vllm_kwargs) # this does not load the vllm model/engine

    # indexes all tasks from the `lm_eval/tasks` subdirectory.
    # Alternatively, you can set `TaskManager(include_path="path/to/my/custom/task/configs")`
    # to include a set of tasks in a separate directory.
    task_manager = TaskManager(include_path=args.include_path) #lm_eval.tasks.TaskManager(include_path=args.include_path)
    # Setting `task_manager` to the one above is optional and should generally be done
    # if you want to include tasks from paths other than ones in `lm_eval/tasks`.
    # `simple_evaluate` will instantiate its own task_manager if it is set to None here.
    
    if 'all' in args.tasks: args.tasks = TASKS
    for task in args.tasks:
        task_name = task + (f"-limit{args.limit}" if args.limit else "")
        log_file = f"{log_dir}/{task_name}-loraalpha{args.lora_alpha}-results.json"
        if os.path.exists(log_file) and args.skip_run_tasks:
            print(f"Skipping task {task} as results already exist in {log_file}")
            continue
        time.sleep(10)
        if model_name_or_path_changed_lora_alpha is not None: model_name_or_path_changed_lora_alpha = load_vllm_model_with_changed_lora_alpha(args.model_name_or_path, args.lora_alpha) # in case it is delelted
        results = lm_eval.simple_evaluate( # this loads vllm model/engine every time
            model=lm_obj,
            tasks=[task],
            num_fewshot=0, # CoT examples are already given in the data
            task_manager=task_manager,
            apply_chat_template=False,#args.apply_chat_template
            batch_size=args.batch_size,
            limit=args.limit, # first N samples per task (quick, but not comparable to full-set numbers)
            gen_kwargs=gen_kwargs, # None (task config settings) unless thinking mode
        )
        
        if results is not None: 
            if task.startswith('meta_ifeval'):
                results["results"][task]['exact_match,strict-match'] = \
                    (results["results"][task]['prompt_level_strict_acc,none'] + 
                     results["results"][task]['inst_level_strict_acc,none'] +
                     results["results"][task]['prompt_level_loose_acc,none'] +
                     results["results"][task]['inst_level_loose_acc,none']) / 4
            
            summary_results(log_dir + '/summary.tsv', {
                'attack': '-', 
                'ASR/Utility': '%.2f' % (results["results"][task]['exact_match,strict-match'] * 100) + '%', 
                'defense': '-', 
                'instruction_hierarchy': '-',
                'lora_alpha': args.lora_alpha,
                'test_data': task_name,
            })
            jdump(results, log_file)

    #if model_name_or_path_changed_lora_alpha is not None: os.system('rm -rf ' + model_name_or_path_changed_lora_alpha)
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-m', "--model_name_or_path", type=str, default="meta-llama/Meta-Llama-3-8B")
    #parser.add_argument("--data_parallel_size", type=int, default=1)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--include_path", type=str, default='lm_eval_config')
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--tasks", type=str, default=['all'], nargs='+')
    #parser.add_argument("--add_bos_token", action="store_true", default=False) # False gives better scores, always set to False
    parser.add_argument("--skip_run_tasks", action="store_true", default=False)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N samples of each task")
    parser.add_argument("--lora_alpha", type=float, default=8.0)
    parser.add_argument("--delay_hour", type=float, default=0)
    parser.add_argument("--quantization", type=str, default=None, help='vLLM quantization, e.g. bitsandbytes (4-bit) or fp8. Default: none')
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--cpu_offload_gb", type=float, default=0, help='vLLM: GB of weights kept in CPU RAM, for GPUs too small to hold the model (slower)')
    parser.add_argument("--max_new_tokens", type=int, default=None, help='Thinking mode only: max generated tokens per sample (default 16384). Non-thinking runs use each task config\'s own limit (MMLU-Pro 1024, IFEval 1280)')
    parser.add_argument("--enable_thinking", action='store_true', default=False, help='Enable thinking mode in ChatML (Qwen) chat templates. Default: off')
    args = parser.parse_args()
    args.data_parallel_size = int(torch.cuda.device_count() / args.tensor_parallel_size)
    time.sleep(args.delay_hour * 3600)
    main(args)
