"""Lesson 6: feed-forward. John writes the logic in logic.md, Claude translates it.

Check with:  python3 lessons/06_feed_forward/check.py
"""
import math


def feed_forward(x, questions, notes):
    """x: [words, d]   questions: [n, d]   notes: [n, d]   ->   [words, d]"""
    out = []
    for word in x:                                          # step 1: every word, on its own
        answers = [sum(a * b for a, b in zip(q, word))      # step 2: dot product with
                   for q in questions]                      #         every question
        answers = [a if a >= 0 else 0 for a in answers]     # step 3: negatives become 0
        back = [0] * len(word)
        for a, note in zip(answers, notes):                 # step 4: answer x its note,
            back = [b + a * w for b, w in zip(back, note)]  #         then added up
        out.append([w + b for w, b in zip(word, back)])     # step 5: add to x
    return out


def swiglu_feed_forward(x, gate, value, notes, rescaled=None):
    """x: [words, d]   gate, value, notes: [n, d]   ->   [words, d]

    rescaled: x after RMSNorm (a later lesson). The questions see this; the add uses x.
    """
    out = []
    for word, seen in zip(x, rescaled or x):
        gates = [sum(a * b for a, b in zip(q, seen)) for q in gate]     # step 1: ask set 1
        values = [sum(a * b for a, b in zip(q, seen)) for q in value]   # step 1: ask set 2
        gates = [a * 1 / (1 + math.exp(-a)) for a in gates]             # step 2: SiLU
        answers = [g * v for g, v in zip(gates, values)]                # step 3: gate x value
        back = [0] * len(word)
        for a, note in zip(answers, notes):                             # step 4: answer x its
            back = [b + a * w for b, w in zip(back, note)]              #         note, added up
        out.append([w + b for w, b in zip(word, back)])                 # step 5: add to x
    return out
