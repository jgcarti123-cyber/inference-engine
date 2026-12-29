"""Two copies of "the": same K before RoPE, different score after. Real Qwen2.5-0.5B, layer 1.

Run:  .venv/bin/python lessons/08_rope/two_the.py
"""
import math
import os

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)
MODEL = "/data/models/Qwen2.5-0.5B"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager").eval()
ids = tok("I saw the dog chase the cat", return_tensors="pt").input_ids
words = [tok.decode([i]).strip() for i in ids[0]]
n, (near, far) = len(words), sorted((i for i, w in enumerate(words) if w == "the"), reverse=True)
att, seen = model.model.layers[0].self_attn, {}
att.q_proj.register_forward_hook(lambda m, a, o: seen.update(q=o[0]))
att.k_proj.register_forward_hook(lambda m, a, o: seen.update(k=o[0]))
real = model(ids, output_attentions=True).attentions[0][0]
Q, K = seen["q"].view(n, 14, 64), seen["k"].view(n, 2, 64)
speed = model.model.rotary_emb.inv_freq
mine = torch.tensor([1_000_000 ** (-i / 32) for i in range(32)])
print(words, "positions of the:", far, near)
print("K of both 'the' identical:", torch.equal(K[far], K[near]))
print("speeds = 1,000,000^(-i/32) radians:", torch.allclose(mine, speed), [round(math.degrees(s), 2) for s in mine[[0, 1, 2, 7, 15, 31]].tolist()])


def turn(v, p):
    a, b = v[:32], v[32:]
    cos, sin = (p * speed).cos(), (p * speed).sin()
    return torch.cat([a * cos - b * sin, a * sin + b * cos])


print(f"{'head':>4}{'no RoPE':>10}{'far':>8}{'near':>8}{'share far':>11}{'share near':>12}")
for h in range(14):
    k = K[:, h // 7]
    raw = [(Q[-1, h] @ k[j] / 8).item() for j in (far, near)]
    s = torch.stack([turn(Q[-1, h], n - 1) @ turn(k[j], j) / 8 for j in range(n)])
    p = s.softmax(0)
    off = (p - real[h, -1]).abs().max().item()
    print(f"{h + 1:>4}{raw[0]:>10.2f}{s[far]:>8.2f}{s[near]:>8.2f}{p[far]:>11.1%}{p[near]:>12.1%}   differs from model by {off:.0e}")
