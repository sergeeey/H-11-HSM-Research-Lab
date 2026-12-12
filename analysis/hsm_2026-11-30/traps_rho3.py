"""Sample with rho1 >= 3 and branching (out-degree up to 3) for the tau* rule (01.12.2026).

Generator as in traps_n78.py, but: n in {5, 6, 7, 8}; out-degree up to 3 (branching); keep graphs with
rho1 in {3, 4} (the stationary prediction is 1/rho). For each screened graph with thresholds at T = 400 and 1000:
  label : violation if local exponent (400 -> 1000) deviates from 1/rho by more than 0.10
          (the violation label of earlier samples was 'exponent near 1'; here we report the deviation
           and whether the exponent is near 1/rho, near 1, or other);
  tau*  : 1/(1 - |lambda_2(P(p*(1000)))|) divided by T = 1000;
  rule  : predicted 'violation' iff tau*/T > 0.2 (fixed cut from n = 4..6).
Time-limited. Writes traps_rho3_rows_<seed>.json.
"""

import json
import sys
import time

import numpy as np

import traps_random as R
from structural_exponent import min_repair_trees

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 404
TIME_LIMIT = float(sys.argv[2]) if len(sys.argv) > 2 else 230
C_FIXED = 0.2
rng = np.random.default_rng(SEED)


def gen(n):
    order = [0] + list(rng.permutation(np.arange(1, n)))
    edges = {}
    types = ["n", "d", "r"]
    probs = [0.05, 0.1, 0.85]
    for idx in range(1, n):
        i = order[idx]
        parent = order[rng.integers(0, idx)]
        edges[(int(i), int(parent))] = "r" if parent == 0 else str(rng.choice(types, p=probs))
    if not any(v == "d" for k, v in edges.items() if k[0] == 0):
        tgt = int(rng.integers(1, n))
        if (0, tgt) not in edges:
            edges[(0, tgt)] = "d"
    out = {i: sum(1 for (a, _) in edges if a == i) for i in range(n)}
    extra = int(rng.integers(n, 2 * n))
    for _ in range(extra):
        i, j = (int(x) for x in rng.integers(0, n, size=2))
        if i == j or out[i] >= 3 or (i, j) in edges:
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
    hi = R.F(n, edges, 0.5, 200)
    return lo is not None and hi is not None and lo < 0 < hi


if __name__ == "__main__":
    R.P_MAX = 0.5
    t0 = time.time()
    rows = []
    cand = rho_hits = screened = 0
    while time.time() - t0 < TIME_LIMIT:
        n = int(rng.choice([5, 6, 7, 8]))
        edges = gen(n)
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
                "ndom": sum(1 for v in ev.values() if v == m),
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
        viol_rule = np.array([r["tau_over_T"] > C_FIXED for r in sel])
        near_one_arr = np.array([abs(r["loc"] - 1.0) < 0.1 for r in sel])
        acc = np.mean(viol_rule == near_one_arr)
        print(
            f"rho={rho}: n={len(sel)}; exponent near 1/rho: {near_inv:.2f}; near 1: {near_one:.2f}; "
            f'tau-rule accuracy for "near 1" label: {acc:.3f}; '
            f"median local exponent {np.median([r['loc'] for r in sel]):.3f}"
        )
    with open(f"traps_rho3_rows_{SEED}.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False)
