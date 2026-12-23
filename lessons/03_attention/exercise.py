"""Lesson 3: attention. John writes the logic in logic.md, Claude translates it.

Check with:  python3 lessons/03_attention/check.py
"""
import importlib.util
import math
from pathlib import Path


def load(lesson):
    """Loads John's code from an earlier lesson."""
    path = Path(__file__).parent.parent / lesson / "exercise.py"
    spec = importlib.util.spec_from_file_location(lesson, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dot = load("01_dot_product").dot
softmax = load("02_softmax").softmax


def attention(Q, K, V):
    """Q, K, V: [tokens, d]   ->   [tokens, d]"""
    d = len(K[0])                                        # numbers in each K vector
    new = []
    for q in Q:                                          # step 4: every token
        scores = [dot(q, k) for k in K]                  # step 1
        scaled = [s / math.sqrt(d) for s in scores]      # step 2
        shares = softmax(scaled)
        parts = [[w * x for x in v] for w, v in zip(shares, V)]   # step 3: multiply
        total = [0] * len(V[0])                          #         and add them together
        for part in parts:
            total = [t + x for t, x in zip(total, part)]
        new.append(total)
    return new
