"""What turning Q and K (RoPE) does in one real head of Qwen2.5-0.5B.

Run:  .venv/bin/python lessons/08_rope/see.py
"""
import math
import os

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/data/models/Qwen2.5-0.5B"
WORD, OTHER, LAYER, HEAD = "bank", "river", 2, 1      # layers and heads count from 1

torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager").eval()
ids = tok("We fished from the river bank and caught a big", return_tensors="pt").input_ids
words = [tok.decode([i]).strip() for i in ids[0]]
b, r, seen = words.index(WORD), words.index(OTHER), {}
att = model.model.layers[LAYER - 1].self_attn
att.q_proj.register_forward_hook(lambda m, a, o: seen.update(q=o[0]))
att.k_proj.register_forward_hook(lambda m, a, o: seen.update(k=o[0]))
real = model(ids, output_attentions=True).attentions[LAYER - 1][0, HEAD - 1, b]

d = att.head_dim
Q = seen["q"].view(len(words), -1, d)[:, HEAD - 1]
K = seen["k"].view(len(words), -1, d)[:, (HEAD - 1) // att.num_key_value_groups]
speed = model.model.rotary_emb.inv_freq               # how far each of the 32 pairs turns per position


def turn(v, position):
    a, c = v[:d // 2], v[d // 2:]                     # pair i is numbers i and i + 32
    cos, sin = (position * speed).cos(), (position * speed).sin()
    return torch.cat([a * cos - c * sin, c * cos + a * sin])


def shares(turning):
    s = torch.stack([(turn(Q[b], b) @ turn(K[j], j) if turning else Q[b] @ K[j]) / math.sqrt(d) for j in range(b + 1)])
    return s, s.softmax(0)


print("degrees per position, first pairs:", [round(math.degrees(s), 1) for s in speed[:5].tolist()],
      " last:", f"{math.degrees(speed[-1]):.5f}")
(s0, p0), (s1, p1) = shares(False), shares(True)
print(f"\n'{WORD}' is token {b}. layer {LAYER}, head {HEAD}")
print(f"{'token':<8}{'away':>5}{'score off':>11}{'share off':>11}{'score on':>10}{'share on':>10}")
for j in range(b + 1):
    print(f"{words[j]:<8}{b - j:>5}{s0[j]:>11.2f}{p0[j]:>11.1%}{s1[j]:>10.2f}{p1[j]:>10.1%}")
print(f"largest difference from the model's own shares: {(p1 - real[:b + 1]).abs().max():.1e}")

print(f"\nsame Q ({WORD}) and same K ({OTHER}), only the positions change")
for q, k in ((6, 6), (6, 5), (6, 4), (6, 3), (6, 1), (101, 100), (1001, 1000), (1003, 1000)):
    print(f"  Q at {q:>4}, K at {k:>4}, {q - k} apart: score {turn(Q[b], q) @ turn(K[r], k) / math.sqrt(d):+.2f}")
