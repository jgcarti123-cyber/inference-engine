"""Compares rms_norm with every RMSNorm in Qwen2.5-0.5B, on a real sentence.

Run:  .venv/bin/python lessons/07_rmsnorm/check_qwen.py
"""
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from exercise import rms_norm

MODEL = "/data/models/Qwen2.5-0.5B"
LIMIT = 1e-4                              # allowed difference, relative to the largest number
torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
calls = []
norms = [(n, m) for n, m in model.named_modules() if type(m).__name__ == "Qwen2RMSNorm"]
for n, m in norms:
    m.register_forward_hook(lambda m, a, o, n=n: calls.append((n, a[0][0], m.weight, o[0])))
model(tok("We fished from the river bank and caught a big", return_tensors="pt").input_ids)

good, worst = 0, 0
for n, x, weight, want in calls:
    got = torch.tensor(rms_norm(x.tolist(), weight.tolist()))
    diff = ((got - want).abs().max() / want.abs().max()).item()
    good, worst = good + (diff < LIMIT), max(worst, diff)
print(f"{good} of {len(norms)} RMSNorms match, worst relative difference {worst:.1e}")
print("PASS" if good == len(norms) else "FAIL", " rms_norm on Qwen")
sys.exit(good != len(norms))
