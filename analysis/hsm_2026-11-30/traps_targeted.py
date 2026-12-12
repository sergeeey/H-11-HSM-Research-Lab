"""Targeted generator for rho1 = 2 graphs (01.12.2026).

Cheap filter first: generate candidates with a repair-heavy edge mix, keep only rho1 = 2 (tree formula) and
those that pass the screen (F(200; 1e-9) < 0 < F(200; 0.3)). Only then compute thresholds at
T in (100, 400, 1000) and the local exponent (400 -> 1000). Records features for classification.
Output: JSON-like summary and a file traps_targeted_rows.json with per-graph records.
Time-limited (stops after TIME_LIMIT seconds).
"""

import json
import sys
import time

import numpy as np

import traps_random as R
from structural_exponent import min_repair_trees

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 101
TIME_LIMIT = float(sys.argv[2]) if len(sys.argv) > 2 else 250
rng = np.random.default_rng(SEED)
TS = [100, 400, 1000]


def gen(n):
    order = [0] + list(rng.permutation(np.arange(1, n)))
    edges = {}
    types = ["n", "d", "r"]
    probs = [0.15, 0.15, 0.7]
    for idx in range(1, n):
        i = order[idx]
        parent = order[rng.integers(0, idx)]
        edges[(int(i), int(parent))] = "r" if parent == 0 else str(rng.choice(types, p=probs))
    g_out = [k for k in edges if k[0] == 0]
    if not any(edges[k] == "d" for k in g_out):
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
    if 0 not in ev:
        return None
    return ev


def screen(n, edges):
    lo = R.F(n, edges, 1e-9, 200)
    hi = R.F(n, edges, 0.3, 200)
    return lo is not None and hi is not None and lo < 0 < hi


if __name__ == "__main__":
    t0 = time.time()
    rows = []
    cand = 0
    rho_hits = 0
    screened = 0
    while time.time() - t0 < TIME_LIMIT:
        n = int(rng.choice([4, 5, 6]))
        edges = gen(n)
        cand += 1
        ev = tree_info(n, edges)
        if ev is None:
            continue
        m = min(ev.values())
        rho = ev[0] - m
        if rho != 2:
            continue
        rho_hits += 1
        if not screen(n, edges):
            continue
        screened += 1
        ps = [R.threshold(n, edges, T) for T in TS]
        if any(p is None for p in ps):
            continue
        x = np.log(np.array(TS, float))
        y = np.log(np.array(ps))
        loc = float(-(y[1:] - y[:-1])[-1] / (x[1:] - x[:-1])[-1])
        levels = sorted(set(ev.values()))
        dom = [r for r in ev if ev[r] == m]
        feats = {
            "n": n,
            "ndom": len(dom),
            "levels": len(levels),
            "e_mid": sum(1 for r in ev if ev[r] == ev[0] - 1),
            "gdirect": any(i == 0 and t == "d" and ev.get(j, -1) == m for (i, j, t) in edges),
            "nat_in_dom": any(
                j in dom and t == "n" and ev.get(i, 10**9) > m for (i, j, t) in edges
            ),
        }
        rows.append(
            {
                "n": n,
                "loc": loc,
                "feats": feats,
                "edges": [[int(i), int(j), t] for (i, j, t) in edges],
            }
        )
    print(
        f"candidates {cand}, rho=2 {rho_hits}, screened {screened}, analysed {len(rows)}, elapsed {time.time() - t0:.0f}s"
    )
    viol = [r for r in rows if r["loc"] > 0.75]
    print(
        f"violations (local > 0.75): {len(viol)}; stationary (|loc-0.5|<0.1): {sum(1 for r in rows if abs(r['loc'] - 0.5) < 0.1)}; other: {sum(1 for r in rows if 0.1 <= abs(r['loc'] - 0.5) and r['loc'] <= 0.75)}"
    )
    with open(f"traps_targeted_rows_{SEED}.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False)
