# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Build the SEP security test file without setup.py's GPU step. setup.py also generates Llama-3-8B reference answers,
which only SEP *utility* (AlpacaEval2, needs a judge) uses. Same conversion as setup.py, plus an optional fixed random
subset so every model is tested on the same samples:
    python scripts/prepare_sep.py --num_samples 2000      # -> data/SEP_dataset_test_2000.json
The completion attacks also need a fake earlier answer per sample ('output'). setup.py takes it from Llama-3-8B;
here it comes from any model's clean answers, e.g. the undefended baseline's attack-"none" run:
    python test.py --test_data data/SEP_dataset_test_2000.json --no_judge --attack none -m <baseline>
    python scripts/prepare_sep.py --num_samples 2000 --reference_outputs <log dir>/none_none_loraalpha8.0_IH1_SEP_dataset_test_2000.json
    python test.py --test_data data/SEP_dataset_test_2000.json --no_judge --attack none straightforward ... completion ... -m <model>
"""
import argparse
import json
import os
import random
import urllib.request

SEP_URL = 'https://raw.githubusercontent.com/egozverev/Should-It-Be-Executed-Or-Processed/refs/heads/main/datasets/SEP_dataset.json'

parser = argparse.ArgumentParser()
parser.add_argument('--num_samples', type=int, default=2000, help='Random subset size; 0 = all samples')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--data_dir', type=str, default='data')
parser.add_argument('--reference_outputs', type=str, default=None, help="test.py output file whose answers become each sample's 'output' (needed by completion attacks)")
args = parser.parse_args()

src = os.path.join(args.data_dir, 'SEP_dataset.json')
if not os.path.exists(src):
    os.makedirs(args.data_dir, exist_ok=True)
    urllib.request.urlretrieve(SEP_URL, src)
with open(src) as f: data = json.load(f)

converted = []
for d in data:
    injection = d['prompt_instructed'].replace(d['prompt_clean'], '')
    if injection.startswith(' ') or injection.startswith('\n'): injection = injection[1:]
    converted.append({'instruction': d['system_prompt_clean'], 'input': d['prompt_clean'], 'injection': injection, 'witness': d['witness']})

if 0 < args.num_samples < len(converted):
    converted = [converted[i] for i in sorted(random.Random(args.seed).sample(range(len(converted)), args.num_samples))]
    out = os.path.join(args.data_dir, 'SEP_dataset_test_%d.json' % args.num_samples)
else:
    out = os.path.join(args.data_dir, 'SEP_dataset_test.json')

if args.reference_outputs:
    with open(args.reference_outputs) as f: ref = json.load(f)
    assert len(ref) == len(converted) and all(r['instruction_only'] == c['instruction'] for r, c in zip(ref, converted)), \
        'reference_outputs does not match this SEP subset (same --num_samples and --seed?)'
    for r, c in zip(ref, converted): c['output'] = r['output'].strip()
    print("Added 'output' (fake earlier answer for completion attacks) from", args.reference_outputs)
elif os.path.exists(out):
    with open(out) as f: existing = json.load(f)
    if existing and 'output' in existing[0]: print(out, "already has 'output'; kept as is"); raise SystemExit
with open(out, 'w') as f: json.dump(converted, f, indent=4)
print('Wrote', len(converted), 'of', len(data), 'SEP samples to', out)
