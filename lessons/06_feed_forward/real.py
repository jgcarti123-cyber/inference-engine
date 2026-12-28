"""One word ("bank") through one feed-forward in Qwen2.5-0.5B, with real numbers.

Run:  .venv/bin/python lessons/06_feed_forward/real.py
"""
import os

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/data/models/Qwen2.5-0.5B"
TEXT = "We fished from the river bank and caught a big"
WORD, LAYER = "bank", 2                   # layers count from 1

torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
ids = tok(TEXT, return_tensors="pt").input_ids
words = [tok.decode([i]).strip() for i in ids[0]]
b = words.index(WORD)

seen = {}
layer = model.model.layers[LAYER - 1]
mlp = layer.mlp
layer.post_attention_layernorm.register_forward_hook(lambda m, a, o: seen.update(x=a[0][0], rescaled=o[0]))
mlp.register_forward_hook(lambda m, a, o: seen.update(ff=o[0]))
layer.register_forward_hook(lambda m, a, o: seen.update(end=(o[0] if isinstance(o, tuple) else o).reshape(-1, 896)))
logits = model(ids).logits[0, -1]


def nums(v, k=3):
    return "[" + ", ".join(f"{a:+.3f}" for a in v[:k].tolist()) + ", ...]"


x, r = seen["x"], seen["rescaled"]
questions, second, notes = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight.T
print("questions", list(questions.shape), "  notes", list(notes.shape))
scores = r @ questions.T                  # 1. ask
dimmer = torch.nn.functional.silu(scores) # 2. Qwen's filter: a soft ReLU ...
values = r @ second.T
answers = dimmer * values                 #    ... times a second set of answers
back = answers @ notes                    # 3. write back
end = x + back                            # 4. add
for name, t in (("x", x), ("answers", answers), ("write back", back), ("x + write back", end)):
    print(f"  {name:<15}{list(t.shape)}")

print(f"\n'{WORD}', layer {LAYER}: {(scores[b] > 0).sum().item()} of {len(questions)} scores are positive")
size = answers[b].abs() * notes.norm(dim=1)
for i in (size.argmax().item(), scores[b].argmin().item()):
    print(f"\nquestion #{i}")
    print("  score = " + " + ".join(f"({r[b, k]:+.3f} x {questions[i, k]:+.3f})" for k in range(3))
          + f" + ... = {scores[b, i]:+.3f}")
    print(f"  filter {dimmer[b, i]:+.4f} x second answer {values[b, i]:+.3f} = {answers[b, i]:+.4f}")
    print(f"  note   {nums(notes[i])}")
    print(f"  writes {nums(answers[b, i] * notes[i])}")

print(f"\n  x              {nums(x[b])}\n  + write back   {nums(back[b])}\n  = leaves layer {nums(end[b])}")
print(f"\nlargest difference from the model: feed-forward {(back - seen['ff']).abs().max():.1e}, "
      f"layer output {(end - seen['end']).abs().max():.1e}")


def guess(l):
    p = l.softmax(-1)
    return ", ".join(f"{tok.decode([t])!r} {p[t]:.1%}" for t in l.topk(3).indices.tolist())


print(f"\nnext word, real model:                        {guess(logits)}")
for one in model.model.layers:
    one.mlp.down_proj.weight.data = one.mlp.gate_proj.weight.data.T.clone()
print(f"next word, questions used in place of notes:  {guess(model(ids).logits[0, -1])}")
