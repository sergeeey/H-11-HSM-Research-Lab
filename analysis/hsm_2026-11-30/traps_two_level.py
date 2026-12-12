"""Test of the two-level rule for the threshold exponent (01.12.2026).

Candidates: rho1 = e_G - min_r e_r (stationary rule), rho2 = e_G - (second smallest distinct tree exponent among
states, if it exists). Hypothesis H: the observed threshold exponent is 1/rho1 when the dominant level is
reached within the horizon, and 1/rho2 otherwise. We test which rule matches the local exponent (400->1000)
for each analysed graph of the bigger generator (seed 11, same graphs as traps_bigger.py).
"""

import numpy as np

import traps_bigger as B
import traps_random as R
from structural_exponent import min_repair_trees

TS = B.TS
rng_seed = 11
B.rng = np.random.default_rng(rng_seed)

counts = {}
rows = []
for trial in range(4000):
    n = int(B.rng.choice([4, 5, 6]))
    edges = B.gen(n)
    tree_edges = [(i, j, "r" if t == "r" else "n") for (i, j, t) in edges]
    e = {r: min_repair_trees(n, tree_edges, r) for r in range(n)}
    ev = {r: v for r, v in e.items() if v is not None}
    if 0 not in ev:
        continue
    rho1 = ev[0] - min(ev.values())
    if rho1 == 0:
        continue
    if not B.screen(n, edges):
        continue
    levels = sorted(set(ev.values()))
    rho2 = ev[0] - levels[1] if len(levels) > 1 else None
    ps = [R.threshold(n, edges, T) for T in TS]
    if any(p is None for p in ps):
        continue
    x = np.log(np.array(TS, float))
    y = np.log(np.array(ps))
    loc = -(y[1:] - y[:-1]) / (x[1:] - x[:-1])
    rows.append((rho1, rho2, float(loc[-1])))

print("analysed:", len(rows))
for key in sorted({(r[0], r[1]) for r in rows}, key=str):
    sel = [r for r in rows if (r[0], r[1]) == key]
    m1 = np.mean([abs(r[2] - 1 / r[0]) < 0.1 for r in sel])
    m2 = np.mean([abs(r[2] - 1 / r[1]) < 0.1 for r in sel]) if key[1] else float("nan")
    print(
        f"(rho1, rho2)={key}: n={len(sel)}; matches 1/rho1: {m1:.2f}; matches 1/rho2: {m2:.2f}; local exps {np.round(sorted(r[2] for r in sel)[:3], 3)}..."
    )
