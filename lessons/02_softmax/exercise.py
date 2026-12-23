"""Lesson 2: softmax. John writes the logic in logic.md, Claude translates it.

Check with:  python3 lessons/02_softmax/check.py
"""
import math


def softmax(scores):
    """scores: [n]   ->   shares: [n]"""
    c = max(scores)                     # step 0: the largest score
    powers = []
    for i in range(len(scores)):        # step 1
        powers.append(math.exp(scores[i] - c))
    total = 0                           # step 2
    for p in powers:
        total = total + p
    shares = []
    for p in powers:                    # step 3
        shares.append(p / total)
    return shares
