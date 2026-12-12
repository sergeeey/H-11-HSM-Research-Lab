"""Cycle 7: generalisation of the commitment result (cycle 5). Model as in dyn_reachable_cycle4.py.
Claim tested: forcing a diagnostic at step s restricts the policy class, so R(forced) is a subset of R(optional).
Exhaustive over all forced-step choices s in {0,1,2} and all free continuation bits.
Reports which optional-profiles are lost and the resource-based reason (budget left at end)."""
import itertools
from fractions import Fraction
src = open("dyn_reachable_cycle4.py", encoding="utf-8").read().split("def policies")[0]
ns = {}; exec(src, ns); simulate = ns["simulate"]

def pols(forced_steps):
    free = [(t, o) for t in range(3) for o in (['wait','diag'] if False else [None])]
    keys = []
    for t in range(3):
        keys.append((t, 'top' if t == 0 else 'known'))
    # decision bits: step0 (1 bit) + step1 (3 bits: unknown/H/D) + step2 (3 bits)
    for bits in itertools.product([0, 1], repeat=7):
        p = {0: (bits[0],), 1: (bits[1], bits[2], bits[3]), 2: (bits[4], bits[5], bits[6])}
        for s in forced_steps:
            if s == 0: p[0] = (1,)
            else: p[s] = (1, 1, 1)
        yield p

def reach(forced):
    S = set()
    for p in pols(forced):
        a0, b0 = simulate(p, 'S0'); a1, b1 = simulate(p, 'S1')
        S.add((Fraction(a0 + a1, 2), Fraction(b0 + b1, 2)))
    return S

Ropt = reach([])
print("optional R size:", len(Ropt), sorted(Ropt))
for forced in [[0], [1], [2], [0, 1]]:
    Rf = reach(forced)
    subset = Rf <= Ropt
    lost = sorted(v for v in Ropt if not any(w[0] >= v[0] and w[1] >= v[1] for w in Rf))
    print(f"force {forced}: R size {len(Rf)}, subset of optional: {subset}, optional profiles not weakly dominated: {lost}")
