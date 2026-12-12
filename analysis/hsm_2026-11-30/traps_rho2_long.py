"""Long-horizon check of rho=2 graphs with one dominant trap that violate the 1/rho law (01.12.2026).
Graphs taken from traps_bigger.py (seed 11): trials 1938, 1877 (n=4), 3886 (n=6). Thresholds at
T = 400, 1600, 6400, 25600; local exponents; predicted 1/rho = 0.5.
"""

import numpy as np

import traps_random as R
from structural_exponent import min_repair_trees

GRAPHS = {
    1938: (4, [(2, 0, "r"), (1, 0, "r"), (3, 1, "r"), (0, 3, "d"), (1, 3, "d"), (0, 2, "n")]),
    1877: (4, [(1, 0, "r"), (2, 1, "r"), (3, 0, "r"), (0, 1, "d"), (1, 2, "n"), (0, 3, "n")]),
    3886: (
        6,
        [
            (2, 0, "r"),
            (3, 2, "r"),
            (5, 3, "r"),
            (4, 5, "n"),
            (1, 5, "r"),
            (0, 5, "d"),
            (1, 0, "r"),
            (3, 5, "n"),
            (0, 2, "n"),
        ],
    ),
}
TS = [400, 1600, 6400, 25600]

for name, (n, edges) in GRAPHS.items():
    tree_edges = [(i, j, "r" if t == "r" else "n") for (i, j, t) in edges]
    e = {r: min_repair_trees(n, tree_edges, r) for r in range(n)}
    ev = {r: v for r, v in e.items() if v is not None}
    m = min(ev.values())
    rho = ev[0] - m
    ps = [R.threshold(n, edges, T) for T in TS]
    print(
        f"trial {name}: n={n}, tree exponents {ev}, rho={rho}, dominant {[r for r in ev if ev[r] == m]}"
    )
    print(f"   p*(T) = {[None if p is None else float(f'{p:.4g}') for p in ps]}")
    if all(p is not None for p in ps):
        x = np.log(np.array(TS, float))
        y = np.log(np.array(ps))
        loc = -(y[1:] - y[:-1]) / (x[1:] - x[:-1])
        print(f"   local exponents: {[round(float(l), 4) for l in loc]}; 1/rho = {1.0 / rho:.3f}")
