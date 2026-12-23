"""Compares softmax with a 50-digit reference built on Python's decimal module."""
import math
import random
import sys
from decimal import Decimal, getcontext

from exercise import softmax

getcontext().prec = 50


def reference(scores):
    powers = [Decimal(s).exp() for s in scores]
    return [float(p / sum(powers)) for p in powers]


def check_softmax():
    rng = random.Random(0)
    cases = [[3, -1], [7, 5], [1, -1], [0], [2, 2, 2]]
    cases += [[rng.gauss(0, 3) for _ in range(n)] for n in (5, 64)]
    cases += [[1000, 999, 995], [-1000, -1001], [-50, 900]]
    for scores in cases:
        got, want = softmax(scores), reference(scores)
        assert len(got) == len(want), f"got length {len(got)}, expected {len(want)}"
        ok = all(math.isclose(g, w, rel_tol=1e-9) for g, w in zip(got, want))
        show = lambda v: [round(x, 3) for x in v[:4]]
        assert ok, f"scores {scores[:4]}: got {show(got)}, expected {show(want)}"


try:
    check_softmax()
    print("PASS  softmax")
except Exception as e:
    print(f"FAIL  softmax: {type(e).__name__}: {e}")
    sys.exit(1)
