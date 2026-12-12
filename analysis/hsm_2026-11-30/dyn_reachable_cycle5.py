"""Cycle 5: committed (forced) diagnosis at t=0 versus optional diagnosis. Same model as cycle 4.
Question: can a committed diagnostic schedule shrink the achievable profile set relative to no diagnosis?"""
import itertools
from fractions import Fraction
import importlib.util, sys
spec = importlib.util.spec_from_file_location("c4", "dyn_reachable_cycle4.py")
src = open("dyn_reachable_cycle4.py", encoding="utf-8").read().split("R0, R1 =")[0]
ns = {}
exec(src, ns)
simulate = ns["simulate"]

def forced_policies():
    for bits in itertools.product([0, 1], repeat=4):
        yield {0: (1,), 1: (bits[0], bits[1], bits[1]), 2: (bits[2], bits[3], bits[3])}

def reach(pols):
    S = set()
    for pol in pols:
        a0, b0 = simulate(pol, 'S0'); a1, b1 = simulate(pol, 'S1')
        S.add((Fraction(a0 + a1, 2), Fraction(b0 + b1, 2)))
    return S

R0 = reach([{0: (0,), 1: (0, 0, 0), 2: (0, 0, 0)}])
RF = reach(forced_policies())
print("no-diagnosis:", sorted(R0))
print("committed diagnosis at t=0 (remaining steps free):", sorted(RF))
lost = [v for v in R0 if not any(w[0] >= v[0] and w[1] >= v[1] for w in RF)]
print("no-diagnosis profiles lost under committed diagnosis:", lost)
