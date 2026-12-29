"""position -> turn -> gap -> score, for one real arrow (pair) and then all 32.

Run:  .venv/bin/python lessons/08_rope/one_pair.py
"""
import contextlib
import io
import math
import runpy
from pathlib import Path

import torch

with contextlib.redirect_stdout(io.StringIO()):
    s = runpy.run_path(str(Path(__file__).with_name("see.py")))
q, k, turn, speed = s["Q"][s["b"]], s["K"][s["r"]], s["turn"], s["speed"]


def show(i, qp, kp):
    """Pair i (from 0) is numbers i and i + 32."""
    deg = math.degrees(speed[i])
    pick = lambda v: (v[i].item(), v[i + 32].item())
    a, b, ta, tb = pick(q), pick(k), pick(turn(q, qp)), pick(turn(k, kp))
    size = math.hypot(*a) * math.hypot(*b)
    start = math.degrees(math.atan2(a[1], a[0]) - math.atan2(b[1], b[0]))
    print(f"\npair {i + 1}, {deg:.1f} deg per word, Q at {qp}, K at {kp}")
    print(f"  Q [{a[0]:.3f}, {a[1]:.3f}] turn {qp * deg:.1f} -> [{ta[0]:.3f}, {ta[1]:.3f}]")
    print(f"  K [{b[0]:.3f}, {b[1]:.3f}] turn {kp * deg:.1f} -> [{tb[0]:.3f}, {tb[1]:.3f}]")
    print(f"  dot after turning {ta[0]:.3f}x{tb[0]:.3f} + {ta[1]:.3f}x{tb[1]:.3f} = {ta[0] * tb[0] + ta[1] * tb[1]:.3f}")
    total = start + (qp - kp) * deg
    print(f"  before turning {a[0] * b[0] + a[1] * b[1]:.3f}; lengths {math.hypot(*a):.3f} x {math.hypot(*b):.3f}, "
          f"start gap {start:.1f} + turn gap {(qp - kp) * deg:.1f} = {total:.1f}, cos {math.cos(math.radians(total)):.3f}, "
          f"score {size * math.cos(math.radians(total)):.3f}")


for i in range(3):
    show(i, 6, 5)
show(0, 6, 3)
for name, qp, kp in (("1 apart", 6, 5), ("3 apart", 6, 3)):
    p = turn(q, qp) * turn(k, kp)
    pairs = p[:32] + p[32:]
    print(f"\n{name}: pairs {[round(v, 2) for v in pairs.tolist()]}")
    print(f"  sum {pairs.sum():.2f}, / sqrt(64) = {pairs.sum() / 8:.2f}")
