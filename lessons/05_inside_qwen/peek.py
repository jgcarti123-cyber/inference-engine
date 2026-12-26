"""Reads real token vectors straight from the model file. Standard library only.

Run:  python3 lessons/05_inside_qwen/peek.py
"""
import importlib.util
import json
import math
import struct
from pathlib import Path

MODEL = Path("/data/models/Qwen2.5-0.5B")
HERE = Path(__file__).parent

spec = importlib.util.spec_from_file_location("lesson1", HERE.parent / "01_dot_product" / "exercise.py")
lesson1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lesson1)
dot = lesson1.dot

vocab = json.loads((MODEL / "vocab.json").read_text())

with open(MODEL / "model.safetensors", "rb") as f:
    size = struct.unpack("<Q", f.read(8))[0]          # first 8 bytes: length of the header
    header = json.loads(f.read(size))                 # header: name, shape and place of each tensor
    info = header["model.embed_tokens.weight"]
    rows, width = info["shape"]
    assert info["dtype"] == "BF16"

    def vector(word):
        """One row of the table: the word's starting vector."""
        row = vocab["\u0120" + word]                   # \u0120 marks "there was a space before"
        f.seek(8 + size + info["data_offsets"][0] + row * width * 2)   # 2 bytes per number
        raw = struct.unpack(f"<{width}H", f.read(width * 2))
        return row, [struct.unpack("<f", struct.pack("<I", x << 16))[0] for x in raw]

    print(f"table: {rows} tokens x {width} numbers ({info['dtype']}, {rows * width * 2 / 1e6:.0f} MB)")
    words = ["river", "bank", "money", "water", "banana"]
    got = {w: vector(w) for w in words}

for w, (row, v) in got.items():
    print(f"{w:<7} id {row:>6}  [{', '.join(f'{x:+.3f}' for x in v[:4])}, ...]")


def cosine(a, b):
    return dot(a, b) / math.sqrt(dot(a, a) * dot(b, b))


print("\nhow much two starting vectors point the same way (1 = same, 0 = unrelated)")
for a, b in [("river", "water"), ("river", "bank"), ("money", "bank"), ("river", "money"), ("banana", "bank")]:
    print(f"  {a:>6} - {b:<6} {cosine(got[a][1], got[b][1]):.2f}")
