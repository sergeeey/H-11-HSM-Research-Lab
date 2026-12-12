"""General (non-chain) graphs with rho1 in {3, 4} for the diagnostic threshold (02.12.2026).

Generator: random in-tree to G (each state's parent is a uniformly random earlier state in a random order,
so the tree is not a chain), edges into G are repairs; extra out-edges up to out-degree 3; n in {5, 6, 7}.
Screen: F(200; 1e-9) < 0 < F(200; 0.5), p in (0, 0.5].
For analysed graphs: local exponent between T = 400 and 1000, tau*/T at p*(1000), and the fixed rule (cut 0.2).
Also records whether the graph is a chain (max out-degree 1 along the in-tree and no branching).
"""

import json
import sys
import time

import numpy as np

import traps_random as R
from structural_exponent import min_repair_trees

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 606
TIME_LIMIT = float(sys.argv[2]) if len(sys.argv) > 2 else 230
C_FIXED = 0.2
rng = np.random.default_rng(SEED)
R.P_MAX = 0.5


def gen(n):
    order = [0] + list(rng.permutation(np.arange(1, n)))
    edges = {}
    for idx in range(1, n):
        i = int(order[idx])
        parent = int(order[rng.integers(0, idx)])
        if parent == 0:
            t = "r"
        else:
            t = str(rng.choice(["n", "d", "r"], p=[0.25, 0.15, 0.6]))
        edges[(i, parent)] = t
    if not any(v == "d" for k, v in edges.items() if k[0] == 0):
        tgt = int(rng.integers(1, n))
        if (0, tgt) not in edges:
            edges[(0, tgt)] = "d"
    out = {i: sum(1 for (a, _) in edges if a == i) for i in range(n)}
    for _ in range(int(rng.integers(n // 2, 2 * n))):
        i, j = (int(x) for x in rng.integers(0, n, size=2))
        if i == j or out[i] >= 3 or (i, j) in edges:
            continue
        edges[(i, j)] = "r" if j == 0 else str(rng.choice(["n", "d", "r"], p=[0.25, 0.15, 0.6]))
        out[i] += 1
    return [(i, j, t) for (i, j), t in edges.items()]


def tree_info(n, edges):
    tree_edges = [(i, j, "r" if t == "r" else "n") for (i, j, t) in edges]
    e = {r: min_repair_trees(n, tree_edges, r) for r in range(n)}
    ev = {r: v for r, v in e.items() if v is not None}
    return ev if 0 in ev else None


def screen(n, edges):
    lo = R.F(n, edges, 1e-9, 200)
    hi = R.F(n, edges, 0.5, 200)
    return lo is not None and hi is not None and lo < 0 < hi


def is_chain(n, edges):
    outdeg = {i: 0 for i in range(n)}
    for i, j, t in edges:
        outdeg[i] += 1
    return all(v <= 1 for v in outdeg.values())


if __name__ == "__main__":
    t0 = time.time()
    rows = []
    cand = rho_hits = screened = 0
    while time.time() - t0 < TIME_LIMIT:
        n = int(rng.choice([5, 6, 7]))
        edges = gen(n)
        cand += 1
        ev = tree_info(n, edges)
        if ev is None:
            continue
        rho = ev[0] - min(ev.values())
        if rho not in (3, 4):
            continue
        rho_hits += 1
        if not screen(n, edges):
            continue
        screened += 1
        p400 = R.threshold(n, edges, 400)
        p1000 = R.threshold(n, edges, 1000)
        if p400 is None or p1000 is None:
            continue
        loc = float(-(np.log(p1000) - np.log(p400)) / (np.log(1000) - np.log(400)))
        P = R.build(n, edges, p1000, True)
        if P is None:
            continue
        w = sorted(np.abs(np.linalg.eigvals(P)), reverse=True)
        tau_T = 1.0 / max(1 - w[1], 1e-15) / 1000.0
        rows.append(
            {
                "n": n,
                "rho": rho,
                "loc": loc,
                "tau_over_T": tau_T,
                "chain": is_chain(n, edges),
                "edges": [[int(i), int(j), t] for (i, j, t) in edges],
            }
        )
    print(
        f"candidates {cand}, rho in {{3,4}} {rho_hits}, screened {screened}, analysed {len(rows)}, elapsed {time.time() - t0:.0f}s"
    )
    for rho in (3, 4):
        sel = [r for r in rows if r["rho"] == rho]
        if not sel:
            print(f"rho={rho}: none analysed")
            continue
        near_inv = np.mean([abs(r["loc"] - 1 / rho) < 0.1 for r in sel])
        near_one = np.mean([abs(r["loc"] - 1.0) < 0.1 for r in sel])
        rule = np.array([r["tau_over_T"] > C_FIXED for r in sel])
        near_one_arr = np.array([abs(r["loc"] - 1.0) < 0.1 for r in sel])
        print(
            f"rho={rho}: n={len(sel)}; near 1/rho: {near_inv:.2f}; near 1: {near_one:.2f}; "
            f"tau-rule accuracy (label near 1): {np.mean(rule == near_one_arr):.3f}; "
            f"median local {np.median([r['loc'] for r in sel]):.3f}; "
            f"non-chain share: {np.mean([not r['chain'] for r in sel]):.2f}"
        )
    with open(f"traps_general_rho34_rows_{SEED}.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False)
