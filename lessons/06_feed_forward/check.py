"""Compares feed_forward with the numbers John worked out by hand."""
import sys

from exercise import feed_forward

x = [[2, 1], [0, 3]]                      # word A, word B
questions = [[1, 0], [1, -1], [-1, 1]]
notes = [[1, 0], [0, 2], [-1, 1]]
by_hand = [[2, 2], [-3, 3]]               # what each word writes back

ok = True
for name, word, back, got in zip("AB", x, by_hand, feed_forward(x, questions, notes)):
    want = [w + b for w, b in zip(word, back)]
    ok &= got == want
    print(f"{'ok   ' if got == want else 'WRONG'} word {name}: got {got}, by hand {want}")
print("PASS  feed_forward" if ok else "FAIL  feed_forward")
sys.exit(not ok)
