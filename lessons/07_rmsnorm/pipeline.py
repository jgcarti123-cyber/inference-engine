"""RMSNorm -> questions -> SwiGLU -> write back -> add, for one word in real Qwen2.5-0.5B.

Follows position 1 of the word and slot 554, and checks the result against the model.
Run:  .venv/bin/python lessons/07_rmsnorm/pipeline.py
"""
import os

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/data/models/Qwen2.5-0.5B"
WORD, LAYER, SLOT = "bank", 2, 554        # layers count from 1

torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
ids = tok("We fished from the river bank and caught a big", return_tensors="pt").input_ids
b = [tok.decode([i]).strip() for i in ids[0]].index(WORD)
layer, seen = model.model.layers[LAYER - 1], {}
norm, mlp = layer.post_attention_layernorm, layer.mlp
norm.register_forward_hook(lambda m, a, o: seen.update(x=a[0][0]))
layer.register_forward_hook(lambda m, a, o: seen.update(end=(o[0] if isinstance(o, tuple) else o).reshape(-1, 896)))
model(ids)


def row(v):
    return "[" + ", ".join(f"{a:+.3f}" for a in v[:3].tolist()) + ", ...]"


def dot(name, q, v):
    p = q * v
    print(f"  {name}: " + " + ".join(f"({v[k]:+.3f} x {q[k]:+.3f})" for k in range(3)) + " + ...")
    print("    running total: " + ", ".join(f"after {k}: {p[:k].sum():+.3f}" for k in (3, 100, 500, 896)))
    return p.sum()


x = seen["x"][b]
print("IN  x", list(seen["x"].shape), " bank", row(x))
total = x.pow(2).sum()
mean = total / 896
root = (mean + 1e-6).sqrt()
r = x / root * norm.weight
print(f"\nRMSNORM  squares add to {total:.3f}, /896 = {mean:.5f}, root = {root:.4f}")
print("  divided", row(x / root), "\n  weight ", row(norm.weight), "\n  result ", row(r))

G, V, N = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight.T
print(f"\nTABLES  gate {list(G.shape)}  value {list(V.shape)}  notes {list(N.shape)}")
for i in (0, 1, SLOT, 4863):
    print(f"  gate question {i:>4}: {row(G[i])}")
print("\nASK")
g, v = dot(f"gate  {SLOT}", G[SLOT], r), dot(f"value {SLOT}", V[SLOT], r)

bright = torch.sigmoid(g)
print(f"\nSWIGLU  brightness {bright:.3f},  SiLU {g:.3f} x {bright:.3f} = {g * bright:.3f},"
      f"  x value {v:.3f} = {g * bright * v:.3f}")
gates, values = G @ r, V @ r
answers = gates * torch.sigmoid(gates) * values
print(f"  all answers {list(answers.shape)}: {(answers.abs() < 0.05).sum()} of 4864 are within 0.05 of zero, "
      f"largest {answers[answers.abs().argmax()]:+.3f}")

print("\nWRITE BACK")
print(f"  slot {SLOT}: {answers[SLOT]:.3f} x note {row(N[SLOT])} = {row(answers[SLOT] * N[SLOT])}")
writes = answers * N[:, 0]                # what every slot writes into position 1
print("  position 1, biggest writes: " + ", ".join(f"slot {i} {writes[i]:+.4f}" for i in writes.abs().topk(4).indices.tolist()))
print(f"  position 1, all 4864 writes added: {writes.sum():+.3f}")
back = answers @ N
end = x + back
print(f"\nADD\n  x          {row(x)}\n  write back {row(back)}\n  OUT        {row(end)}")
print(f"  size (rms) of x {x.pow(2).mean().sqrt():.3f}, of write back {back.pow(2).mean().sqrt():.3f}")
print(f"\nlargest difference from the model: {(end - seen['end'][b]).abs().max():.1e}")
