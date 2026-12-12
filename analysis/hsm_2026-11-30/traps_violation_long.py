"""Long-horizon check of the violating graphs found in traps_large.py (01.12.2026).

For graphs with rho = 1 and several dominant trap states, the local exponent of p*(T) at T in (400, 1600)
was about 2 (not 1/rho = 1). Here we extend T to 6400 and 25600 to see whether the exponent converges to 2,
stays at 1, or drifts. Also prints the tree exponents e_r for each graph.
"""

import numpy as np

import traps_random as R
from structural_exponent import min_repair_trees

N = 5
GRAPHS = {
    "trial 220": [
        (4, 0, "r"),
        (2, 0, "r"),
        (1, 2, "r"),
        (3, 2, "r"),
        (1, 0, "r"),
        (0, 4, "r"),
        (0, 3, "n"),
        (2, 1, "n"),
    ],
    "trial 253": [
        (1, 0, "r"),
        (3, 0, "r"),
        (2, 3, "r"),
        (4, 1, "d"),
        (0, 1, "r"),
        (3, 1, "r"),
        (0, 2, "n"),
    ],
    "trial 48": [
        (2, 0, "r"),
        (3, 0, "r"),
        (1, 3, "r"),
        (4, 3, "r"),
        (4, 2, "r"),
        (1, 2, "r"),
        (0, 1, "r"),
        (0, 4, "n"),
    ],
}

for name, edges in GRAPHS.items():
    tree_edges = [(i, j, "r" if t == "r" else "n") for (i, j, t) in edges]
    e = {r: min_repair_trees(N, tree_edges, r) for r in range(N)}
    ev = {r: v for r, v in e.items() if v is not None}
    dom = min(ev.values())
    rho = ev[0] - dom
    Ts = [400, 1600, 6400, 25600]
    ps = [R.threshold(N, edges, T) for T in Ts]
    print(f"{name}: tree exponents {ev}; rho={rho}; dominant {[r for r in ev if ev[r] == dom]}")
    print(f"   p*(T) = {[None if p is None else round(p, 7) for p in ps]}")
    if all(p is not None for p in ps):
        x = np.log(np.array(Ts, float))
        y = np.log(np.array(ps))
        loc = -(y[1:] - y[:-1]) / (x[1:] - x[:-1])
        print(f"   local exponents: {[round(float(l), 4) for l in loc]}; 1/rho = {1.0 / rho:.3f}")
