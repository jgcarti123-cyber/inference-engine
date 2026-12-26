"""Look inside Qwen2.5-0.5B with real numbers, on 10 tokens.

transformers is the reference. The attention is recomputed by hand, and with John's
own dot and softmax, and compared with what the model computed.

Run:  .venv/bin/python lessons/05_inside_qwen/look.py
"""
import importlib.util
import math
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

MODEL = "/data/models/Qwen2.5-0.5B"
TEXT = "We fished from the river bank and caught a big"
HERE = Path(__file__).parent


def load(lesson):
    """Loads John's code from an earlier lesson."""
    spec = importlib.util.spec_from_file_location(lesson, HERE.parent / lesson / "exercise.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dot = load("01_dot_product").dot
softmax = load("02_softmax").softmax
torch.set_grad_enabled(False)
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager")
model = model.to(device).eval()
ids = tok(TEXT, return_tensors="pt").input_ids.to(device)
words = [tok.decode([i]).strip() for i in ids[0]]
n = len(words)

seen = {}
layers = model.model.layers
for L, layer in enumerate(layers):
    layer.input_layernorm.register_forward_hook(lambda m, a, out, L=L: seen.__setitem__(("in", L), out))
    layer.self_attn.register_forward_hook(lambda m, a, out, L=L: seen.__setitem__(("out", L), out[0]))
out = model(ids, output_attentions=True)


def by_hand(L):
    """Recomputes layer L's attention. Returns q, k, v, scores, shares, output."""
    att, x = layers[L].self_attn, seen[("in", L)]
    d = att.head_dim
    q, k, v = (p(x).view(1, n, -1, d).transpose(1, 2) for p in (att.q_proj, att.k_proj, att.v_proj))
    cos, sin = model.model.rotary_emb(x, torch.arange(n, device=device)[None])
    q, k = apply_rotary_pos_emb(q, k, cos, sin)          # adds word position (phase 1)
    q, k, v = q[0], k[0], v[0]
    k7, v7 = (t.repeat_interleave(q.shape[0] // t.shape[0], dim=0) for t in (k, v))
    scores = q @ k7.transpose(-1, -2) / math.sqrt(d)
    future = torch.ones(n, n, dtype=torch.bool, device=device).triu(1)
    shares = scores.masked_fill(future, -math.inf).softmax(-1)
    joined = (shares @ v7).transpose(0, 1).reshape(1, n, -1)
    return q, k, v, scores, shares, att.o_proj(joined)


print(f"\n1. TEXT -> {n} TOKENS")
for i, (w, t) in enumerate(zip(words, ids[0].tolist())):
    print(f"   {i:>2}  {w:<8} id {t}")

table = model.model.embed_tokens.weight
x0 = table[ids[0]]
bank, river = words.index("bank"), words.index("river")
print(f"\n2. TOKEN -> VECTOR   table {list(table.shape)}   x {list(x0.shape)}")
print(f"   'bank' starts as {[round(a, 3) for a in x0[bank, :6].tolist()]} ... ({x0.shape[1]} numbers)")

q, k, v, *_ = by_hand(0)
print(f"\n3. LAYER 1   Q {list(q.shape)}   K {list(k.shape)}   V {list(v.shape)}   [heads, tokens, numbers]")
print(f"   'bank' Q, head 1: {[round(a, 2) for a in q[0, bank, :6].tolist()]} ...")

# the head, out of all layers, where "bank" looks most at "river"
all_shares = torch.stack([a[0] for a in out.attentions])          # [layers, heads, n, n]
flat = all_shares[:, :, bank, river].flatten().argmax().item()
L, H = divmod(flat, all_shares.shape[1])
q, k, v, scores, shares, _ = by_hand(L)
print(f"\n4. WHO 'bank' LISTENS TO   (layer {L + 1}, head {H + 1}: picked because it favours 'river')")
print("   token      score   share")
for j in range(bank + 1):
    print(f"   {words[j]:<8} {scores[H, bank, j].item():>7.2f}  {shares[H, bank, j].item():>6.1%}")

print("\n5. CHECKS against the model (largest difference, 0 is perfect)")
worst_share = worst_out = 0.0
for i in range(len(layers)):
    *_, s, o = by_hand(i)
    worst_share = max(worst_share, (s - out.attentions[i][0]).abs().max().item())
    worst_out = max(worst_out, (o - seen[("out", i)]).abs().max().item())
print(f"   by hand, all {len(layers)} layers: shares {worst_share:.1e}   layer output {worst_out:.1e}")

kh = H // (q.shape[0] // k.shape[0])                     # which of the 2 K sets this head uses
Q, K = q[H].tolist(), k[kh].tolist()
d = len(Q[0])
mine = [softmax([dot(Q[i], K[j]) / math.sqrt(d) if j <= i else -math.inf for j in range(n)])
        for i in range(n)]
diff = max(abs(mine[i][j] - out.attentions[L][0, H, i, j].item()) for i in range(n) for j in range(n))
print(f"   your dot + softmax, layer {L + 1} head {H + 1}: {diff:.1e}")

print("\n6. NEXT TOKEN (from the last token's vector, after all layers)")
prob = out.logits[0, -1].softmax(-1)
for p, t in zip(*(a.tolist() for a in prob.topk(5))):
    print(f"   {tok.decode([t])!r:<12} {p:.1%}")

panels = [("layer 1, head 1", all_shares[0, 0]),
          (f"layer {L + 1}, head {H + 1} (bank -> river)", all_shares[L, H]),
          ("average of all layers and heads", all_shares.mean((0, 1)))]
fig, axes = plt.subplots(1, 3, figsize=(17, 6), constrained_layout=True)
future = torch.ones(n, n, dtype=torch.bool).triu(1)
cmap = plt.get_cmap("Blues").with_extremes(bad="#d0d0d0")
for ax, (title, grid) in zip(axes, panels):
    im = ax.imshow(grid.cpu().masked_fill(future, float("nan")).numpy(), cmap=cmap, vmin=0)
    ax.set_title(title)
    ax.set_xticks(range(n), words, rotation=60, ha="right")
    ax.set_yticks(range(n), words)
    ax.set_xlabel("looks at")
    fig.colorbar(im, ax=ax, shrink=0.6)
axes[0].set_ylabel("token")
fig.suptitle("Attention shares in Qwen2.5-0.5B (grey = masked: the future)")
fig.savefig(HERE / "attention.png", dpi=110)
print(f"\nPicture saved: {HERE / 'attention.png'}")
