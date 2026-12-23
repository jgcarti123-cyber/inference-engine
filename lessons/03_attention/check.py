"""Compares attention with an independent reference."""
import math
import random
import sys

from exercise import attention


def reference(Q, K, V):
    d = len(K[0])
    out = []
    for q in Q:
        s = [math.sumprod(q, k) / math.sqrt(d) for k in K]
        top = max(s)
        p = [math.exp(x - top) for x in s]
        w = [x / sum(p) for x in p]
        out.append([math.sumprod(w, col) for col in zip(*V)])
    return out


def check_attention():
    rng = random.Random(0)
    grid = lambda t, d: [[rng.gauss(0, 1) for _ in range(d)] for _ in range(t)]
    cases = [([[1, 0], [0, 1], [2, 0]], [[1, 0], [0, 1], [1, 1]], [[10, 0], [0, 10], [5, 5]])]
    cases += [(grid(t, d), grid(t, d), grid(t, d)) for t, d in ((1, 4), (3, 2), (5, 8))]
    for Q, K, V in cases:
        got, want = attention(Q, K, V), reference(Q, K, V)
        size = f"tokens={len(Q)}, d={len(Q[0])}"
        assert len(got) == len(want) and len(got[0]) == len(want[0]), f"{size}: wrong shape"
        for i, (g, w) in enumerate(zip(got, want)):
            ok = all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9) for a, b in zip(g, w))
            show = lambda v: [round(x, 3) for x in v]
            assert ok, f"{size}, token {i}: got {show(g)}, expected {show(w)}"


try:
    check_attention()
    print("PASS  attention")
except NotImplementedError:
    print("TODO  attention")
    sys.exit(1)
except Exception as e:
    print(f"FAIL  attention: {type(e).__name__}: {e}")
    sys.exit(1)
