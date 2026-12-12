"""rho1 = 3, 4 graphs with branching: chain base + random extras, repair range p up to 0.5 (01.12.2026).

Base: a damage chain of length k in {3, 4}: G -d-> 1 -n-> 2 -n-> ... -n-> k, with repairs i -> i-1 ('r') for all i >= 1.
Extras: 0..2 additional states (n_extra), random edges (out-degree <= 2 per state; edges into G are repairs).
Keep graphs with rho1 in {3, 4} (tree formula), screened by F(200; 1e-9) < 0 < F(200; 0.5), with p in (0, 0.5].
For each analysed graph: local exponent (400 -> 1000), tau*/T at p*(1000), and the fixed tau rule (cut 0.2).
"""

import json
import sys
import time

import numpy as np

import traps_random as R
from structural_exponent import min_repair_trees

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 505
TIME_LIMIT = float(sys.argv[2]) if len(sys.argv) > 2 else 230
C_FIXED = 0.2
rng = np.random.default_rng(SEED)
R.P_MAX = 0.5


def gen():
    k = int(rng.choice([3, 4]))
    extra = int(rng.integers(0, 3))
    n = k + 1 + extra
    edges = {(0, 1): "d"}
    for i in range(1, k):
        edges[(i, i + 1)] = "n"
    for i in range(1, k + 1):
        edges[(i, i - 1)] = "r"
    out = {i: sum(1 for (a, _) in edges if a == i) for i in range(n)}
    for _ in range(int(rng.integers(1, 2 * n))):
        i, j = (int(x) for x in rng.integers(0, n, size=2))
        if i == j or out.get(i, 0) >= 2 or (i, j) in edges:
            continue
        if j == 0:
            t = "r"
        else:
            t = str(rng.choice(["n", "d", "r"], p=[0.3, 0.2, 0.5]))
        edges[(i, j)] = t
        out[i] = out.get(i, 0) + 1
    return n, [(i, j, t) for (i, j), t in edges.items()]


def tree_info(n, edges):
    tree_edges = [(i, j, "r" if t == "r" else "n") for (i, j, t) in edges]
    e = {r: min_repair_trees(n, tree_edges, r) for r in range(n)}
    ev = {r: v for r, v in e.items() if v is not None}
    return ev if 0 in ev else None


def screen(n, edges):
    lo = R.F(n, edges, 1e-9, 200)
    hi = R.F(n, edges, 0.5, 200)
    return lo is not None and hi is not None and lo < 0 < hi


if __name__ == "__main__":
    t0 = time.time()
    rows = []
    cand = rho_hits = screened = 0
    while time.time() - t0 < TIME_LIMIT:
        n, edges = gen()
        cand += 1
        ev = tree_info(n, edges)
        if ev is None:
            continue
        m = min(ev.values())
        rho = ev[0] - m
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
            f"median local exponent {np.median([r['loc'] for r in sel]):.3f}; "
            f"median tau*/T {np.median([r['tau_over_T'] for r in sel]):.3f}"
        )
    with open(f"traps_rho3_chain_rows_{SEED}.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False)
