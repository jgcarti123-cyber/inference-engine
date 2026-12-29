"""The word "cat" through one real attention head with RoPE: Q, K, V -> turn -> scores -> output.

Run:  .venv/bin/python lessons/08_rope/cat.py
"""
import math
import os

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, LAYER, HEAD = "/data/models/Qwen2.5-0.5B", 1, 14      # layers and heads count from 1
torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager").eval()
ids = tok("I saw the dog chase the cat", return_tensors="pt").input_ids
words = [tok.decode([i]).strip() for i in ids[0]]
n, c, h = len(words), len(words) - 1, HEAD - 1
layer, seen = model.model.layers[LAYER - 1], {}
att = layer.self_attn
for name in "qkv":
    getattr(att, name + "_proj").register_forward_hook(lambda m, a, o, name=name: seen.__setitem__(name, o[0]))
att.o_proj.register_forward_hook(lambda m, a, o: seen.update(joined=a[0][0], mixed=o[0]))
layer.input_layernorm.register_forward_hook(lambda m, a, o: seen.update(x=a[0][0], rescaled=o[0]))
real = model(ids, output_attentions=True).attentions[LAYER - 1][0, h, c]

Q = seen["q"].view(n, 14, 64)[:, h]
K, V = (seen[s].view(n, 2, 64)[:, h // 7] for s in "kv")
speed = model.model.rotary_emb.inv_freq
row = lambda v, k=3: "[" + ", ".join(f"{a:.3f}" for a in v[:k].tolist()) + ", ...]"


def turn(v, p):
    a, b = v[:32], v[32:]
    cos, sin = (p * speed).cos(), (p * speed).sin()
    return torch.cat([a * cos - b * sin, a * sin + b * cos])


print("x      ", row(seen["x"][c]), "\nrescaled", row(seen["rescaled"][c]))
print("Q cat  ", row(Q[c]))
for j in (2, 5):
    print(f"K the({j})", row(K[j]), f"  V the({j})", row(V[j]))
print("K same:", torch.equal(K[2], K[5]), " V same:", torch.equal(V[2], V[5]))

q = turn(Q[c], c)
for i in (0, 1):
    deg = math.degrees(speed[i])
    print(f"\narrow {i + 1} (numbers {i + 1} and {i + 33}), {deg:.1f} deg per word")
    for name, v, p in (("Q cat", Q[c], c), ("K the", K[5], 5), ("K the", K[2], 2)):
        t = turn(v, p)
        print(f"  {name} at {p}: [{v[i]:.3f}, {v[i + 32]:.3f}]  turn {p * deg:.1f} (cos {math.cos(p * speed[i]):.3f}, "
              f"sin {math.sin(p * speed[i]):.3f})  -> [{t[i]:.3f}, {t[i + 32]:.3f}]")
    for p in (5, 2):
        t = turn(K[p], p)
        print(f"  with the({p}): {q[i] * t[i] + q[i + 32] * t[i + 32]:.3f}"
              f"   (no turning: {Q[c, i] * K[p, i] + Q[c, i + 32] * K[p, i + 32]:.3f})")

print("\nall 32 arrows added")
for p in (5, 2):
    prod = q * turn(K[p], p)
    pairs = prod[:32] + prod[32:]
    print(f"  the({p}): first 8 {[round(a, 1) for a in pairs[:8].tolist()]}, other 24 = {pairs[8:].sum():.1f}, "
          f"sum {pairs.sum():.1f}, /8 = {pairs.sum() / 8:.2f}")

scores = torch.stack([q @ turn(K[j], j) / 8 for j in range(n)])
plain = K @ Q[c] / 8
share, share0 = scores.softmax(0), plain.softmax(0)
print(f"\n{'token':<7}{'no RoPE':>9}{'share':>8}{'RoPE':>9}{'share':>8}   V")
for j in range(n):
    print(f"{words[j]:<7}{plain[j]:>9.2f}{share0[j]:>8.1%}{scores[j]:>9.2f}{share[j]:>8.1%}   {row(V[j])}")
print("\nshare x V")
for j in range(n):
    print(f"  {words[j]:<6}{share[j]:.4f} x V = {row(share[j] * V[j])}")
out = share @ V
print("head output", row(out), list(out.shape), "  without RoPE", row(share0 @ V))
joined = seen["joined"][c]
print("joined", list(joined.shape), " after mixing", row(seen["mixed"][c]))
print("x + attention", row(seen["x"][c] + seen["mixed"][c]))
print(f"\nchecks against the model: shares {(share - real).abs().max():.0e}, "
      f"head output {(out - joined[h * 64:(h + 1) * 64]).abs().max():.0e}")
