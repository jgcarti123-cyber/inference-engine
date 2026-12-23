"""Lesson 1: the dot product, then matrix x vector.

Plain Python only: loops, no libraries. John writes the logic in logic.md,
Claude translates it here step by step.
Check your work with:  python3 lessons/01_dot_product/check.py
"""


def dot(a, b):
    """a: [n]   b: [n]   ->   one number"""
    total = 0                         # step 1
    for i in range(len(a)):           # step 2
        total = total + a[i] * b[i]   # step 3
    return total                      # step 4


def matvec(M, x):
    """M: [rows, n]   x: [n]   ->   [rows]"""
    totals = [0] * len(M)                             # step 1
    for n in range(len(x)):                           # step 2: only n keeps increasing
        for i in range(len(M)):                       #         every total moves together
            totals[i] = totals[i] + M[i][n] * x[n]
    return totals                                     # step 3
