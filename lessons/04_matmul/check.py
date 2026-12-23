"""Compares matmul with a reference built on math.sumprod."""
import math
import random
import sys

from exercise import matmul


def check_matmul():
    rng = random.Random(0)
    grid = lambda r, c: [[rng.gauss(0, 1) for _ in range(c)] for _ in range(r)]
    for m, n, p in ((1, 1, 1), (2, 3, 2), (3, 2, 4), (5, 5, 5), (16, 8, 1), (1, 7, 6)):
        A, B = grid(m, n), grid(n, p)
        C = matmul(A, B)
        size = f"[{m},{n}] x [{n},{p}]"
        assert len(C) == m and all(len(row) == p for row in C), f"{size}: expected shape [{m},{p}]"
        for i in range(m):
            for j in range(p):
                want = math.sumprod(A[i], [row[j] for row in B])
                assert math.isclose(C[i][j], want, rel_tol=1e-9, abs_tol=1e-9), \
                    f"{size} at row {i}, column {j}: got {C[i][j]}, expected {want}"


try:
    check_matmul()
    print("PASS  matmul")
except NotImplementedError:
    print("TODO  matmul")
    sys.exit(1)
except Exception as e:
    print(f"FAIL  matmul: {type(e).__name__}: {e}")
    sys.exit(1)
