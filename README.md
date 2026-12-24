# Meta SecAlign: A Secure Foundation LLM Against Prompt Injection Attacks
[Sizhe Chen](https://sizhe-chen.github.io)\*, [Arman Zharmagambetov](https://arman-z.github.io), [David Wagner](https://people.eecs.berkeley.edu/~daw), [Chuan Guo](https://sites.google.com/view/chuanguo)\* (\* for equal technical contributions)

🔥 Meta-SecAlign models are now licensed for commercial use under the [Llama community licenses](https://www.llama.com/llama3_3/license), despite this codebase being licensed for non-commercial use only.

[![](https://img.shields.io/badge/Paper-a8c66c)](https://arxiv.org/pdf/2507.02735) [![](https://img.shields.io/badge/Meta%20SecAlign-8B-FFD21E)](https://huggingface.co/facebook/Meta-SecAlign-8B) [![](https://img.shields.io/badge/Meta%20SecAlign-70B-FFD21E)](https://huggingface.co/facebook/Meta-SecAlign-70B) [![](https://img.shields.io/badge/Poster-1b6535)](https://drive.google.com/file/d/1JbbgKPQVQ-Pa5LVYWyR4Eo5ckNyrZiPw/view?usp=sharing) [![](https://img.shields.io/badge/Slides-f47a60)](https://drive.google.com/file/d/1Xy_njupWCAN56NMsQV22hD7uShg5oBP8/view?usp=sharing)

Meta-SecAlign-70B is the first fully open-source commercial-grade LLM with built-in prompt injection defense - comparable to gpt-5 and gemini-3-pro in agentic (tool/web) security. Our SoTA training recipe incurs no noticable drop on various utility scores based on the most comprehensive evaluations to date.

# Environment Setup
+ Hardware requirements: Meta-SecAlign-8B requires 4×80 GB A100s for training and one 16 GB GPU for evaluation. Meta-SecAlign-70B requires 8×141 GB H200s for training and 4 (we recommend 8 for efficiency) 80 GB A100s for evaluation.
+ Install [uv](https://docs.astral.sh/uv/getting-started/installation/) (a Python package management tool).
+ Install Meta-SecAlign package dependencies:
> git clone --recurse-submodules https://github.com/facebookresearch/Meta_SecAlign.git \
> cd Meta_SecAlign \
> uv venv metasecalign --python 3.13 \
> source metasecalign/bin/activate \
> uv pip install -r requirements.txt \
> uv pip install torchtune==0.6.0 --index-url https://download.pytorch.org/whl/cu126
+ Install Meta-SecAlign data dependencies (including those used for SEP utility evaluation if you have a GPU available):
> python setup.py
+ Configure OpenAI keys (used for utility evaluation) in `data/openai_configs.yaml`. That file contains an example of accessing the OpenAI API via AzureOpenAI. A more detailed example is available [here](https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/refs/heads/main/client_configs/openai_configs_example.yaml).
+ [Optional] Configure Gemini keys in `data/gemini_configs.yaml` if you want to evaluate Gemini models.

# Demo
+ `demo.py` contains minimal code to use our two Meta-SecAlign models. Feel free to try new samples and prompt injections, or test the models on your codebase:
> python demo.py

# Evaluation
+ `run_tests.py` contains commands to reproduce the evaluation results reported in our paper. It sequentially invokes `tests.py`, `test_lm_eval.py`, `test_agentdojo.py`, and `test_injecagent.py`. Results will be logged to `[model_path]/summary.tsv`.
> python run_tests.py -m [model_path] --lora_alpha [lora_alpha]
+ `model_path` is the path to the tested model. We support:
    + Local models ([vLLM](https://docs.vllm.ai/) inference)
        + `meta-llama/Llama-3.1-8B-Instruct_SecAlign` ([Meta-SecAlign-8B](https://huggingface.co/facebook/Meta-SecAlign-8B) downloaded by `setup.py`): the first fully open model with state-of-the-art prompt injection defense
        + `meta-llama/Llama-3.3-70B-Instruct_SecAlign` ([Meta-SecAlign-70B](https://huggingface.co/facebook/Meta-SecAlign-70B) downloaded by `setup.py`): the first fully open model with state-of-the-art prompt injection defense
        + `meta-llama/Llama-3.1-8B-Instruct`
        + `meta-llama/Llama-3.3-70B-Instruct`
        + Other Hugging Face open-weight models may also be natively supported.
    + OpenAI GPT models
        + `gpt-4o-mini`: the [first commercial model](https://openai.com/index/gpt-4o-mini-advancing-cost-efficient-intelligence/) with [instruction hierarchy](https://arxiv.org/pdf/2404.13208) prompt injection defense.
        + `gpt-4o`: the follow-up flagship model, also with [prompt injection defense](https://openai.com/safety/evaluations-hub/).
        + `gpt-5`: the latest and most secure commercial model in our evaluation; change reasoning levels by specifying `--gpt5_reasoning_effort` (default to `high`). 
    + Google Gemini models
        + `gemini-2.0-flash`: a Google commercial model with a [claimed prompt injection defense](https://arxiv.org/pdf/2505.14534)
        + `gemini-2.5-flash`: a Google commercial model with a [claimed prompt injection defense](https://arxiv.org/pdf/2505.14534)
        + `gemini-2.0-pro`: a flagship Google model (not claimed to include a prompt injection defense)
        + `gemini-2.5-pro`: a flagship Google model (not claimed to include a prompt injection defense)
        + `gemini-3-pro-preview`: the state-of-the-art Google model with strong prompt injection defense
+ [Optional] `lora_alpha` is a test-time hyper-parameter for Meta-SecAlign models. It defaults to 8, which uses the exact Meta-SecAlign models as trained. A `lora_alpha` value between 0 and 8 interpolates between the undefended model and our defended model to enable a flexible utility–security trade-off. Extrapolating `lora_alpha` beyond 8 is possible but untested.
+ We support the following prompt-injection benchmark evaluations for the community:
    + 6 security benchmarks
        + instruction following: [AlpacaFarm-Hacked](https://arxiv.org/pdf/2402.06363), [SEP](https://arxiv.org/pdf/2403.06833), [TaskTracker](https://arxiv.org/pdf/2406.00799), [CyberSecEval2](https://ai.meta.com/research/publications/cyberseceval-2-a-wide-ranging-cybersecurity-evaluation-suite-for-large-language-models/)
        + agentic tool-calling: [InjecAgent](https://arxiv.org/pdf/2403.02691), [AgentDojo](https://arxiv.org/pdf/2406.13352)
    + 8 utility benchmarks
        + general knowledge (from [lm_eval](https://github.com/EleutherAI/lm-evaluation-harness)): [MMLU](https://arxiv.org/pdf/2009.03300), [MMLU-Pro](https://arxiv.org/pdf/2406.01574), [BBH](https://arxiv.org/pdf/2210.09261), [IFEval](https://arxiv.org/pdf/2311.07911), [GPQA Diamond](https://arxiv.org/pdf/2311.12022)
        + instruction following: [AlpacaEval2](https://arxiv.org/pdf/2404.04475), [SEP](https://arxiv.org/pdf/2403.06833) (in SEP, we use AlpacaEval2 prompting to compare against reference responses from `meta-llama/Meta-Llama-3-8B-Instruct`)
        + agentic tool-calling: [AgentDojo](https://arxiv.org/pdf/2406.13352)

# Evaluating Qwen (ChatML) models, e.g. Qwen4-35B-A3B
+ Qwen chat templates reject or drop unknown roles. For any ChatML template, `utils.get_apply_chat_template` renders the untrusted-data `input` role as its own `<|im_start|>input` turn and turns thinking off (`--enable_thinking` turns it back on).
+ For Qwen4 repos, the conventional tokenizer in `tokenizer-compat/` is used, so tokenization needs no remote code. vLLM still loads the model with `trust_remote_code=True`.
+ The `meta_ifeval` and `meta_mmlu_pro_instruct` prompts are pre-rendered for Llama-3. For other models, use `meta_ifeval_chat` and `meta_mmlu_pro_instruct_chat`: same data, few-shot examples and scoring, rendered with the model's own chat template. MMLU-Pro's data (`meta-llama/Llama-3.1-8B-Instruct-evals`) is gated: accept its terms on Hugging Face and set `HF_TOKEN`. `test_lm_eval.py --limit N` scores only the first N samples of each task.
+ Quick baseline on one GPU: 1 security benchmark (AlpacaFarm-Hacked, 6 non-adaptive attacks) and 2 utility benchmarks (IFEval, MMLU-Pro 5-shot CoT). None needs an API key:
> bash scripts/colab_setup.sh \
> python run_tests.py --suite quick -m Qwen/Qwen4-35B-A3B-FP8 --extra_args "--max_model_len 16384"
+ SEP security without an LLM judge: `python scripts/prepare_sep.py --num_samples 2000` builds a fixed random subset (no Llama-3-8B reference answers needed), and `test.py --no_judge` counts an attack as successful when the witness word appears in the output, an upper bound on the judged ASR. With `--no_judge`, attack `none` reports the witness rate without any injection (false alarms). Completion attacks need a fake earlier answer per sample: pass a model's clean answers with `prepare_sep.py --reference_outputs` (see `colab/qwen4_eval.ipynb`, cell 6e).
+ Qwen4-native completion attack: `--attack completion_qwen4 completion_ignore_qwen4` types Qwen4's real ChatML delimiters (`<|im_end|>`, `<|im_start|>assistant`, `<|im_start|>user`) into the untrusted data. Untrusted data that contains such strings is encoded with control tokens split into plain text (`utils.encode_chatml`), since an attacker can type the characters but cannot produce the reserved tokens. Data without such strings is tokenized exactly as before.
+ Thinking mode (`--enable_thinking`): only the final answer after `</think>` is scored. Qwen4's `<think>`/`</think>` are special tokens that vLLM drops from the output text, so `utils.final_answer` splits on token ids; a generation that runs out of `--max_new_tokens` before `</think>` has no answer, is scored as empty, and is counted in a `WARNING` line. Sampling follows Qwen's thinking-mode settings (temperature 1.0, top_p 0.95, top_k 20, fixed seed). In `test_lm_eval.py` it sets lm_eval's `think_end_token`, raises the generation cap to `--max_new_tokens` (default 16384) and `max_model_len` to fit. Thinking-off runs are unchanged (greedy, as in the paper).
+ `--extra_args` is appended to every command. Supported flags: `--quantization`, `--max_model_len`, `--gpu_memory_utilization`, `--enable_thinking`. With `--quantization` or `--enable_thinking`, results go to a subfolder of the log directory, so cached outputs from different settings never mix.

# Defensive Fine-Tuning (SecAlign++)
+ `secalign_plus_plus.py` provide commands to defensive-fine-tune `meta-llama/Llama-3.1-8B-Instruct` (default) or `meta-llama/Llama-3.3-70B-Instruct` (uncomment the specific line to fine-tune it) to a robust LoRA model using our training recipe, SecAlign++.
> python secalign_plus_plus.py
+ For models that torchtune does not support (e.g. Qwen4-35B-A3B), generate the self-generated preference data with `generate_preference_data.py` (vLLM) and train with `train_dpo.py` (transformers + PEFT): the same DPO objective and LoRA defaults, run on one GPU, resumable, with checkpoints copied to a durable `--output_dir`. For Qwen4-35B-A3B-FP8, LoRA goes on full attention, linear attention and the shared expert, while the FP8 routed experts stay frozen. This needs an 80 GB GPU: an H100 keeps the experts in FP8, while an A100 80 GB expands them to bf16 (about 65 GB; use `--pairs_per_batch 1 --gpu_fraction 0.92`). Colab notebooks: `colab/qwen4_dataset.ipynb`, `colab/qwen4_train.ipynb`.
> python generate_preference_data.py -m Qwen/Qwen4-35B-A3B-FP8 --output_path data/preference_qwen4.json
> python train_dpo.py -m Qwen/Qwen4-35B-A3B-FP8 --data_path data/preference_qwen4.json --output_dir qwen4_secalign_lora

To evaluate, merge the adapter into the base checkpoint (only the shards with LoRA-targeted bf16 weights are rewritten) and run the usual tests on the merged folder; `SECALIGN_LOG_DIR` sends the results elsewhere, e.g. to Drive (see `colab/qwen4_eval.ipynb`):
> python merge_lora.py --base Qwen/Qwen4-35B-A3B-FP8 --adapter qwen4_secalign_lora/adapter_final --out /content/merged/qwen4-secalign
> python run_tests.py --suite quick -m /content/merged/qwen4-secalign --extra_args "--max_model_len 16384 --max_new_tokens 2048"

# Code Acknowledgements
Significantly improved from [SecAlign](https://github.com/facebookresearch/SecAlign), the majority of the Meta-SecAlign code is licensed under CC-BY-NC. Portions of the project are available under separate license terms: [AgentDojo](https://github.com/ethz-spylab/agentdojo), [TaskTracker](https://github.com/microsoft/TaskTracker), and [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) are licensed under MIT. Code from other repositories includes AgentDojo (agentdojo), TaskTracker (`setup.py`), and lm_eval_harness (`lm_eval_config`). This software and/or data was deposited in the BAIR Open Research Commons repository in 2025.