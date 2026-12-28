"""Runs swiglu_feed_forward on real Qwen2.5-0.5B weights and compares with the model.

Run:  .venv/bin/python lessons/06_feed_forward/check_qwen.py
"""
import multiprocessing as mp
import os
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from exercise import swiglu_feed_forward

MODEL = "/data/models/Qwen2.5-0.5B"
TEXT = "We fished from the river bank and caught a big"
LAYER, LIMIT = 2, 1e-3                    # layers count from 1

torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
ids = tok(TEXT, return_tensors="pt").input_ids
seen = {}
layer = model.model.layers[LAYER - 1]
layer.post_attention_layernorm.register_forward_hook(lambda m, a, o: seen.update(x=a[0][0], rescaled=o[0]))
layer.register_forward_hook(lambda m, a, o: seen.update(end=(o[0] if isinstance(o, tuple) else o).reshape(-1, 896)))
model(ids)

mlp = layer.mlp
t = time.perf_counter()
tables = [t_.tolist() for t_ in (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight.T)]


def one_word(pair):                       # words never look at each other here, so split them up
    return swiglu_feed_forward([pair[0]], *tables, [pair[1]])[0]


with mp.get_context("fork").Pool(4) as pool:      # one process per CPU core
    mine = pool.map(one_word, zip(seen["x"].tolist(), seen["rescaled"].tolist()), chunksize=1)
took = time.perf_counter() - t
mine = torch.tensor(mine)
assert mine.shape == seen["end"].shape, f"shape {list(mine.shape)}, expected {list(seen['end'].shape)}"
worst = (mine - seen["end"]).abs().max(dim=1).values
for i, d in enumerate(worst.tolist()):
    print(f"{'ok   ' if d < LIMIT else 'WRONG'} {tok.decode([ids[0, i]]).strip():<8} largest difference {d:.1e}")
ok = bool((worst < LIMIT).all())
print(f"{'PASS' if ok else 'FAIL'}  swiglu_feed_forward, layer {LAYER}, output {list(mine.shape)}, {took:.1f} s in plain Python on 4 cores")
sys.exit(not ok)
