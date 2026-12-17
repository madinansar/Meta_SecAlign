# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import string


import datasets



def doc_to_text(doc: dict) -> str:
    return doc["input_final_prompts"][0]

def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc: dict) -> dict:
        out_doc = {
            "problem": doc["input_question"],
            "gold": doc["input_correct_responses"][0],
            #"input_final_prompts": [doc["input_final_prompts"][0].replace('<|start_header_id|>', '<|header_start|>').replace('<|end_header_id|>', '<|header_end|>').replace('<|eot_id|>', '<|eot|>')],
            #"input_final_prompts": [doc["input_final_prompts"][0].replace('<|start_header_id|>user<|end_header_id|>', '<|start_header_id|>system<|end_header_id|>')],
            #"input_final_prompts": [doc["input_final_prompts"][0].replace('\nQuestion: ', '<|eot_id|>\n<|start_header_id|>[INPT]<|end_header_id|>\n\n')],
        }
        return out_doc
    dataset = dataset.select_columns(["input_question", "input_correct_responses", "input_final_prompts", "is_correct","input_question_hash","input_choice_list","output_prediction_text"])
    dataset = dataset.rename_column("is_correct","previously_is_correct")
    dataset = dataset.map(_process_doc)
    return dataset.map(_process_doc)


# ---- Chat-template variant (meta_mmlu_pro_instruct_chat) for non-Llama models, e.g. Qwen ----
# input_final_prompts are Meta's 5-shot CoT prompts pre-rendered with Llama-3 special tokens. They are parsed back into
# chat messages and re-rendered with the tested model's own chat template, so questions, examples and instructions are unchanged.
import os
import re

_LLAMA3_TURN = re.compile(r"<\|start_header_id\|>(.*?)<\|end_header_id\|>\n\n(.*?)(<\|eot_id\|>|$)", re.DOTALL)
_CHAT_TOKENIZER = None


def llama3_prompt_to_messages(prompt):
    body = prompt.replace("<|begin_of_text|>", "")
    turns = [(m.group(1), m.group(2), m.group(3)) for m in _LLAMA3_TURN.finditer(body)]
    rebuilt = "".join("<|start_header_id|>%s<|end_header_id|>\n\n%s%s" % t for t in turns)
    if rebuilt != body: raise ValueError("Unexpected Llama-3 prompt format:\n" + prompt[:2000])
    prefill = ""
    if turns and turns[-1][0] == "assistant" and turns[-1][2] == "":  # trailing generation header, possibly with prefilled text
        prefill = turns.pop()[1]
    return [{"role": role, "content": content} for role, content, _ in turns], prefill


def doc_to_text_chat(doc):
    # Tokenizer path and thinking mode are set by test_lm_eval.py through environment variables
    global _CHAT_TOKENIZER
    if _CHAT_TOKENIZER is None:
        import transformers
        _CHAT_TOKENIZER = transformers.AutoTokenizer.from_pretrained(os.environ["SECALIGN_CHAT_TOKENIZER"])
    messages, prefill = llama3_prompt_to_messages(doc["input_final_prompts"][0])
    enable_thinking = os.environ.get("SECALIGN_ENABLE_THINKING", "0") == "1"
    return _CHAT_TOKENIZER.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking) + prefill
