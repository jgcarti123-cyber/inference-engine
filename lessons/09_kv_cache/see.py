"""Are the saved K's and V's still right when a new word arrives? Real Qwen2.5-0.5B.

Run:  .venv/bin/python lessons/09_kv_cache/see.py
"""
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/data/models/Qwen2.5-0.5B"
torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
old = tok("I saw the dog chase the cat", return_tensors="pt").input_ids
new = tok(" up", return_tensors="pt").input_ids
n = old.shape[1]
both = torch.cat([old, new], 1)


def drawers(cache):
    return [(layer.keys, layer.values) for layer in cache.layers]


run1 = model(old, use_cache=True)
saved = [(k.clone(), v.clone()) for k, v in drawers(run1.past_key_values)]
full = model(both, use_cache=True)                                   # everything again
fast = model(new, cache=run1.past_key_values)              # only the new word

k = saved[0][0]
per_token = len(saved) * 2 * k.shape[1] * k.shape[3]
print(f"{len(saved)} drawers, each K {list(k.shape[1:])} = [sets, tokens, numbers]")
print(f"numbers saved per token: {per_token}, in FP16 {per_token * 2 / 1024:.0f} KB")
gap = max(((a - b[:, :, :n]).abs().max() / a.abs().max()).item()
          for s, f in zip(saved, drawers(full.past_key_values)) for a, b in zip(s, f))
layers = min((saved[i][0] - saved[i + 1][0]).abs().max().item() for i in range(len(saved) - 1))
print(f"old tokens' K and V, 7 tokens vs 8 tokens: largest relative difference {gap:.0e}")
print(f"K in one layer vs the next: differs by at least {layers:.1f}")
a, b = full.logits[0, -1].softmax(-1), fast.logits[0, -1].softmax(-1)
same = a.argmax() == b.argmax()
print(f"next word, all 8 tokens again: {tok.decode([a.argmax()])!r} {a.max():.1%}")
print(f"next word, 1 token + cache:    {tok.decode([b.argmax()])!r} {b.max():.1%}")
ok = bool(same) and gap < 1e-4 and (a - b).abs().max() < 1e-4 and per_token == 6144
print("PASS" if ok else "FAIL")
sys.exit(not ok)
