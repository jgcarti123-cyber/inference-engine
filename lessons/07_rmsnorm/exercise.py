"""Lesson 7: RMSNorm. John writes the logic in logic.md, Claude translates it.

Check with:  python3 lessons/07_rmsnorm/check.py
"""
import math


def rms_norm(x, weight, tiny=0.000001):
    """x: [words, d]   weight: [d]   ->   [words, d]"""
    d = len(weight)
    out = []
    for row in x:                                   # step 6: every word, on its own
        squares = [a * a for a in row]              # step 1: square each number
        mean = sum(squares) / d                     # step 2: add them up, divide by d
        root = math.sqrt(mean + tiny)               # step 3: root (tiny: never divide by 0)
        row = [a / root for a in row]               # step 4: divide each number by it
        out.append([a * w for a, w in zip(row, weight)])    # step 5: times the learned weight
    return out
