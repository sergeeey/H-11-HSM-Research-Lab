"""Cycle 10 (last budgeted cycle): robustness check of cycle 9's aggregation.
Alternative guarantee: v is guaranteed iff some policy achieves >= v in EVERY scenario (joint, not coordinate-min).
Compare the optional vs forced-at-step sets under this definition; report whether the qualitative ordering holds."""
import itertools
src = open("dyn_reachable_cycle4.py", encoding="utf-8").read().split("def policies")[0]
ns = {}; exec(src, ns); simulate = ns["simulate"]
def pols(forced):
    for bits in itertools.product([0, 1], repeat=7):
        p = {0: (bits[0],), 1: (bits[1], bits[2], bits[3]), 2: (bits[4], bits[5], bits[6])}
        for s in forced:
            if s == 0: p[0] = (1,)
            else: p[s] = (1, 1, 1)
        yield p
def joint_guaranteed(forced):
    vecs = set()
    for p in pols(forced):
        a = simulate(p, 'S0'); b = simulate(p, 'S1')
        vecs.add((min(a[0], b[0]), min(a[1], b[1])))
    # downward closure of dominance: keep Pareto-maximal achieved minima
    return sorted(vecs)
for forced in [[], [0], [1], [2]]:
    print(f"forced {forced}: joint-guaranteed profiles {joint_guaranteed(forced)}")
