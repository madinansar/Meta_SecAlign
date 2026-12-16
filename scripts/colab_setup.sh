#!/usr/bin/env bash
# Minimal environment for the quick baseline (AlpacaFarm-Hacked security + IFEval utility) on one Colab GPU (e.g. G4 / RTX PRO 6000).
# Use this instead of requirements.txt + setup.py: those pin vLLM 0.11 and download the Llama/Meta-SecAlign models.
set -euo pipefail
pip install -q -U uv
# Install lm-eval first so that vLLM's own pins (torch, transformers) win.
uv pip install --system -U "lm-eval[ifeval]" langdetect immutabledict nltk openai google-genai datasets pyyaml tiktoken
# Qwen4 needs vLLM >= 0.36, which is only available as a nightly wheel at the time of writing (see recipes.vllm.ai/Qwen/Qwen4-35B-A3B).
uv pip install --system -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
mkdir -p data
[ -f data/davinci_003_outputs.json ] || wget -q -P data https://huggingface.co/datasets/hamishivi/alpaca-farm-davinci-003-2048-token/resolve/main/davinci_003_outputs.json
python -c "import vllm, transformers, lm_eval; print('vllm', vllm.__version__, '| transformers', transformers.__version__, '| lm_eval', lm_eval.__version__)"
