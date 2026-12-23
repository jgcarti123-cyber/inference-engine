"""Lesson 4: matrix multiplication. John writes the logic in logic.md, Claude translates it.

Check with:  python3 lessons/04_matmul/check.py
"""


def matmul(A, B):
    """A: [m, n]   B: [n, p]   ->   [m, p]"""
    m, n, p = len(A), len(B), len(B[0])
    C = [[0] * p for _ in range(m)]                 # the answer grid, [m, p]
    for i in range(m):                              # step 2: every (i, j)
        for j in range(p):
            for k in range(n):                      # steps 2 and 3: row i of A with
                C[i][j] = C[i][j] + A[i][k] * B[k][j]   # column j of B, multiply and add
    return C
