"""Compares rms_norm with the numbers worked out by hand."""
import math
import sys

from exercise import rms_norm

ok = True
for name, weight, want in (("divide only (weight all 1)", [1, 1], [0.2, 1.4]),
                           ("with the learned weight", [3, 0.5], [0.6, 0.7])):
    got = rms_norm([[1, 7]], weight)[0]
    good = all(math.isclose(g, w, abs_tol=1e-4) for g, w in zip(got, want))
    ok &= good
    print(f"{'ok   ' if good else 'WRONG'} {name}: got {[round(g, 3) for g in got]}, by hand {want}")
print("PASS  rms_norm" if ok else "FAIL  rms_norm")
sys.exit(not ok)
