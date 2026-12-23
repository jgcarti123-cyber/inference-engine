"""Compares exercise.py with Python's built-in math.sumprod."""
import math
import random
import sys

from exercise import dot, matvec


def close(got, want):
    return math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-9)


def check_dot():
    rng = random.Random(0)
    for n in (1, 2, 3, 64, 896):
        a = [rng.gauss(0, 1) for _ in range(n)]
        b = [rng.gauss(0, 1) for _ in range(n)]
        got, want = dot(a, b), math.sumprod(a, b)
        assert close(got, want), f"n={n}: got {got}, expected {want}"


def check_matvec():
    rng = random.Random(1)
    for rows, n in ((1, 1), (2, 3), (3, 2), (32, 64)):
        M = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(rows)]
        x = [rng.gauss(0, 1) for _ in range(n)]
        got = matvec(M, x)
        assert len(got) == rows, f"[{rows},{n}] x [{n}]: got length {len(got)}, expected {rows}"
        for i, row in enumerate(M):
            want = math.sumprod(row, x)
            assert close(got[i], want), f"row {i}: got {got[i]}, expected {want}"


failed = False
for name, check in (("dot", check_dot), ("matvec", check_matvec)):
    try:
        check()
        print(f"PASS  {name}")
    except NotImplementedError:
        failed = True
        print(f"TODO  {name}")
    except Exception as e:
        failed = True
        print(f"FAIL  {name}: {type(e).__name__}: {e}")
sys.exit(failed)
