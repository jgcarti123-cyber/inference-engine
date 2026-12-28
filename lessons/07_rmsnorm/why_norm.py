"""How big "bank" gets through Qwen2.5-0.5B, and the next word with RMSNorm's divide removed.

Run:  .venv/bin/python lessons/07_rmsnorm/why_norm.py
"""
import os

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/data/models/Qwen2.5-0.5B"
torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
ids = tok("We fished from the river bank and caught a big", return_tensors="pt").input_ids
b = [tok.decode([i]).strip() for i in ids[0]].index("bank")
rms = lambda v: v.pow(2).mean().sqrt().item()

seen = {}
for L, layer in enumerate(model.model.layers, 1):
    layer.post_attention_layernorm.register_forward_hook(
        lambda m, a, o, L=L: seen.__setitem__(L, (rms(a[0][0, b]), rms(a[0][0, b] / rms(a[0][0, b])))))


def guess():
    p = model(ids).logits[0, -1].softmax(-1)
    return ", ".join(f"{tok.decode([t])!r} {p[t]:.1%}" for t in p.topk(3).indices.tolist())


print("with RMSNorm:   ", guess())
for L in (1, 2, 6, 12, 18, 23, 24):
    print(f"  layer {L:>2}: typical size of 'bank' before {seen[L][0]:7.2f}   after the divide {seen[L][1]:.2f}")
norms = [m for m in model.modules() if type(m).__name__ == "Qwen2RMSNorm"]
for m in norms:
    m.forward = lambda x, m=m: x * m.weight          # keep the learned weight, drop the divide
print(f"divide removed from all {len(norms)}:", guess())
