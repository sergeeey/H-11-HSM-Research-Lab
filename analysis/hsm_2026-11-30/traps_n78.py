"""Targeted rho1=2 sample with n in {7, 8} and an external test of the tau* rule (01.12.2026).

Same generator as traps_targeted.py, with n in {7, 8}. For each analysed graph:
  label  : violation if the local exponent of p*(T) between T = 400 and T = 1000 exceeds 0.75;
  tau*   : 1/(1 - |lambda_2|) at p*(1000);
  rule   : predict violation iff tau*/T > 0.2 with the cut FIXED from the n in {4,5,6} sample (no refit).
Time-limited. Writes traps_n78_rows.json.
"""

import json
import sys
import time

import numpy as np

import traps_random as R
from structural_exponent import min_repair_trees

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 303
TIME_LIMIT = float(sys.argv[2]) if len(sys.argv) > 2 else 240
C_FIXED = 0.2
rng = np.random.default_rng(SEED)


def gen(n):
    order = [0] + list(rng.permutation(np.arange(1, n)))
    edges = {}
    types = ["n", "d", "r"]
    probs = [0.15, 0.15, 0.7]
    for idx in range(1, n):
        i = order[idx]
        parent = order[rng.integers(0, idx)]
        edges[(int(i), int(parent))] = "r" if parent == 0 else str(rng.choice(types, p=probs))
    if not any(v == "d" for k, v in edges.items() if k[0] == 0):
        tgt = int(rng.integers(1, n))
        if (0, tgt) not in edges:
            edges[(0, tgt)] = "d"
    out = {i: sum(1 for (a, _) in edges if a == i) for i in range(n)}
    for _ in range(n):
        i, j = (int(x) for x in rng.integers(0, n, size=2))
        if i == j or out[i] >= 2 or (i, j) in edges:
            continue
        edges[(i, j)] = "r" if j == 0 else str(rng.choice(types, p=probs))
        out[i] += 1
    return [(i, j, t) for (i, j), t in edges.items()]


def tree_info(n, edges):
    tree_edges = [(i, j, "r" if t == "r" else "n") for (i, j, t) in edges]
    e = {r: min_repair_trees(n, tree_edges, r) for r in range(n)}
    ev = {r: v for r, v in e.items() if v is not None}
    return ev if 0 in ev else None


def screen(n, edges):
    lo = R.F(n, edges, 1e-9, 200)
    hi = R.F(n, edges, 0.3, 200)
    return lo is not None and hi is not None and lo < 0 < hi


def thr(n, edges, T):
    return R.threshold(n, edges, T)


if __name__ == "__main__":
    t0 = time.time()
    rows = []
    cand = rho2 = screened = 0
    while time.time() - t0 < TIME_LIMIT:
        n = int(rng.choice([7, 8]))
        edges = gen(n)
        cand += 1
        ev = tree_info(n, edges)
        if ev is None:
            continue
        m = min(ev.values())
        if ev[0] - m != 2:
            continue
        rho2 += 1
        if not screen(n, edges):
            continue
        screened += 1
        p400 = thr(n, edges, 400)
        p1000 = thr(n, edges, 1000)
        if p400 is None or p1000 is None:
            continue
        loc = float(-(np.log(p1000) - np.log(p400)) / (np.log(1000) - np.log(400)))
        P = R.build(n, edges, p1000, True)
        if P is None:
            continue
        w = sorted(np.abs(np.linalg.eigvals(P)), reverse=True)
        tau = 1.0 / max(1 - w[1], 1e-15)
        rows.append(
            {
                "n": n,
                "loc": loc,
                "tau_over_T": tau / 1000.0,
                "edges": [[int(i), int(j), t] for (i, j, t) in edges],
            }
        )
    print(
        f"candidates {cand}, rho=2 {rho2}, screened {screened}, analysed {len(rows)}, elapsed {time.time() - t0:.0f}s"
    )
    if rows:
        viol = np.array([r["loc"] > 0.75 for r in rows])
        pred = np.array([r["tau_over_T"] > C_FIXED for r in rows])
        print(f"violations: {viol.sum()} of {len(rows)} (base rate {viol.mean():.3f})")
        print(f"rule tau*/T > {C_FIXED} (fixed from n=4..6): accuracy {np.mean(pred == viol):.3f}")
        print(
            f"  tau*/T median: violating {np.median([r['tau_over_T'] for r, v in zip(rows, viol) if v]):.3f}, "
            f"stationary {np.median([r['tau_over_T'] for r, v in zip(rows, viol) if not v]):.3f}"
        )
        mid = np.array([0.1 <= abs(r["loc"] - 0.5) and r["loc"] <= 0.75 for r in rows])
        print(f"intermediate exponents (neither 0.5 nor >0.75): {mid.sum()}")
    with open(f"traps_n78_rows_{SEED}.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False)
