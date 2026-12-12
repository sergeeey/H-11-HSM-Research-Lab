"""Cycle 9: expected-profile sets (cycles 3-7) vs per-scenario guaranteed (robust) profiles.
Guaranteed set: profiles achieved in EVERY scenario by one policy (no averaging), per energy-safe reasoning
(arXiv 1602.07565: expected-cost objectives give no guarantee per run). Same model as cycle 7."""
import itertools
from fractions import Fraction
src = open("dyn_reachable_cycle4.py", encoding="utf-8").read().split("def policies")[0]
ns = {}; exec(src, ns); simulate = ns["simulate"]
def pols(forced):
    for bits in itertools.product([0, 1], repeat=7):
        p = {0: (bits[0],), 1: (bits[1], bits[2], bits[3]), 2: (bits[4], bits[5], bits[6])}
        for s in forced:
            if s == 0: p[0] = (1,)
            else: p[s] = (1, 1, 1)
        yield p
def guaranteed(forced):
    G = set()
    for p in pols(forced):
        prof = [simulate(p, sc) for sc in ['S0', 'S1']]
        G.add(tuple(min(x[k] for x in prof) for k in range(2)))  # per-profile worst case over scenarios
    return G
def expected(forced):
    E = set()
    for p in pols(forced):
        a = [simulate(p, sc) for sc in ['S0','S1']]
        E.add((Fraction(a[0][0]+a[1][0],2), Fraction(a[0][1]+a[1][1],2)))
    return E
for forced in [[], [0], [1], [2]]:
    print(f"forced {forced}: expected-set max A={max(v[0] for v in expected(forced))}, "
          f"guaranteed (worst-case) set={sorted(guaranteed(forced))}")
