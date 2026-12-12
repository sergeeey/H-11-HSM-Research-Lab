"""Is the optimal POMDP value monotone in false-alarm rate f (more noise = less info)? Grid-convergence check.
Uses pomdp_diag.py with a finer grid to exclude interpolation artefacts.
"""

import numpy as np

import pomdp_diag as P


def run(grid_n, T, a, f, r=0.8, d=0.1, q=0.2):
    P.GRID = np.linspace(0.0, 1.0, grid_n)
    V = P.value_tables(T, d, q, a, f, r)
    return float(np.interp(1.0, P.GRID, V))


for grid_n in (2001, 8001):
    row = []
    for f in (0.0, 0.05, 0.2, 0.5):
        row.append((f, round(run(grid_n, 10, 0.5, f), 6)))
    print(f"grid {grid_n}: T=10, a=0.5, r=0.8 -> optimal value by f: {row}")

for grid_n in (2001, 8001):
    row = []
    for f in (0.0, 0.05, 0.2, 0.5):
        row.append((f, round(run(grid_n, 2, 0.5, f), 6)))
    print(f"grid {grid_n}: T=2, a=0.5 -> {row}")
