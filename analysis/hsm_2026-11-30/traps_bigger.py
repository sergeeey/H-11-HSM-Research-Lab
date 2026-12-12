"""Bigger generator for graphs with several traps and a diagnostic threshold (01.12.2026).

Design (fixes the bottleneck of traps_large.py):
  - G = 0 has no natural inflow: every edge into G is a repair ('r'), so G is not dominant by inflow;
  - G has at least one diagnosis-damage edge ('d') out, so F(T;0) < 0 (diagnosis hurts at p -> 0);
  - every non-G state has a parent earlier in a random order (in-tree to G);
  - 1 to 2 extra out-edges per state; n in {4, 5, 6}.
Pre-screen (cheap): T = 200, sign of F at p = 1e-9 must be negative and at p = 0.3 positive.
Full analysis for screened graphs: thresholds at T = 100, 400, 1000 (bisection), rho from trees,
local exponent between T = 400 and 1000, deviation from 1/rho. Output summary and violating examples.
"""

import sys
import time

import numpy as np

import traps_random as R
from structural_exponent import min_repair_trees

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
TRIALS = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
TS = [100, 400, 1000]


def gen(n):
    order = [0] + list(rng.permutation(np.arange(1, n)))
    edges = {}
    for idx in range(1, n):
        i = order[idx]
        parent = order[rng.integers(0, idx)]
        if parent == 0:
            t = "r"
        else:
            t = str(rng.choice(["n", "d", "r"], p=[0.3, 0.2, 0.5]))
        edges[(i, parent)] = t
    # G must have a damage edge out: add one (to a random non-G state) if absent
    g_out = [k for k in edges if k[0] == 0]
    if not any(edges[k] == "d" for k in g_out):
        tgt = int(rng.integers(1, n))
        if (0, tgt) not in edges:
            edges[(0, tgt)] = "d"
    out = {i: sum(1 for (a, _) in edges if a == i) for i in range(n)}
    for _ in range(n):
        i, j = (int(x) for x in rng.integers(0, n, size=2))
        if i == j or out[i] >= 2 or (i, j) in edges or j == 0 and False:
            continue
        if j == 0:
            t = "r"
        else:
            t = str(rng.choice(["n", "d", "r"], p=[0.3, 0.2, 0.5]))
        edges[(i, j)] = t
        out[i] += 1
    return [(i, j, t) for (i, j), t in edges.items()]


def tree_rho(n, edges):
    tree_edges = [(i, j, "r" if t == "r" else "n") for (i, j, t) in edges]
    e = {r: min_repair_trees(n, tree_edges, r) for r in range(n)}
    ev = {r: v for r, v in e.items() if v is not None}
    if 0 not in ev:
        return None, None
    m = min(ev.values())
    return ev[0] - m, sum(1 for v in ev.values() if v == m)


def screen(n, edges):
    lo = R.F(n, edges, 1e-9, 200)
    hi = R.F(n, edges, 0.3, 200)
    return lo is not None and hi is not None and lo < 0 and hi > 0


if __name__ == "__main__":
    t0 = time.time()
    stats = {
        "generated": 0,
        "no_rho": 0,
        "rho0": 0,
        "screen_fail": 0,
        "no_threshold": 0,
        "analysed": 0,
    }
    rows = []
    for trial in range(TRIALS):
        n = int(rng.choice([4, 5, 6]))
        edges = gen(n)
        stats["generated"] += 1
        rho, ndom = tree_rho(n, edges)
        if rho is None:
            stats["no_rho"] += 1
            continue
        if rho == 0:
            stats["rho0"] += 1
            continue
        if not screen(n, edges):
            stats["screen_fail"] += 1
            continue
        ps = [R.threshold(n, edges, T) for T in TS]
        if any(p is None for p in ps):
            stats["no_threshold"] += 1
            continue
        stats["analysed"] += 1
        x = np.log(np.array(TS, float))
        y = np.log(np.array(ps))
        loc = -(y[1:] - y[:-1]) / (x[1:] - x[:-1])
        dev = abs(loc[-1] - 1.0 / rho)
        rows.append(
            {
                "trial": trial,
                "n": n,
                "rho": rho,
                "ndom": ndom,
                "loc": loc,
                "dev": dev,
                "edges": edges,
            }
        )
        if time.time() - t0 > 3000:
            break
    print("stats:", stats, "elapsed", round(time.time() - t0, 1), "s")
    viol = [r for r in rows if r["dev"] > 0.10]
    print(f"analysed graphs: {len(rows)}; violations (dev > 0.10): {len(viol)}")
    groups = {}
    for r in rows:
        groups.setdefault((r["rho"], r["ndom"]), []).append(r["dev"])
    for k in sorted(groups):
        v = groups[k]
        frac = np.mean([d > 0.10 for d in v])
        print(
            f"  (rho, dominant traps) = {k}: n={len(v)}, violation fraction={frac:.2f}, median dev={np.median(v):.3f}"
        )
    for r in sorted(viol, key=lambda r: -r["dev"])[:5]:
        print(
            f"  trial {r['trial']} n={r['n']} rho={r['rho']} ndom={r['ndom']} local={np.round(r['loc'], 3)} edges={r['edges']}"
        )
