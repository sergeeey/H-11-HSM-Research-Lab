"""Large random sample of graphs for power-law violations of the diagnostic threshold (01.12.2026).

Graphs: n = 5 states, G = 0. Each non-G state has a parent earlier in a random order (G reachable from all).
Edges into G are repairs only ('r'), so that G is not dominant by natural inflow (this removed the
ρ = 0 bias of the first version). Extra edges: at most two out-edges per state.
Edge types: 'n' natural (0.3, both policies), 'd' diagnosis damage (0.2, diagnosing only), 'r' repair (p, diagnosing only).
F(T;p) = sum_t [P_full(G_t) - P_nat(G_t)]; threshold by bisection on (1e-9, 0.3) at T in (100, 400, 1600).
rho = e_G - min_r e_r (min_repair_trees, 'r' edges cost 1). Violation: |local exponent (400->1600) - 1/rho| > 0.10.
Records the number of dominant states (states attaining min_r e_r).
"""

import numpy as np

import traps_random as R
from structural_exponent import min_repair_trees

N = 5
rng = np.random.default_rng(2026)
TS = [100, 400, 1600]


def pick_type(j):
    if j == 0:
        return "r"
    return str(rng.choice(["n", "d", "r"], p=[0.3, 0.2, 0.5]))


def gen():
    order = [0] + list(rng.permutation(np.arange(1, N)))
    edges = {}
    for idx in range(1, N):
        i = order[idx]
        parent = order[rng.integers(0, idx)]
        edges[(i, parent)] = pick_type(parent)
    out = {i: sum(1 for (a, _) in edges if a == i) for i in range(N)}
    for _ in range(N):
        i, j = rng.integers(0, N, size=2)
        if i == j or out[i] >= 2 or (i, j) in edges:
            continue
        edges[(i, j)] = pick_type(j)
        out[i] += 1
    return [(i, j, t) for (i, j), t in edges.items()]


def dominant_count(edges):
    tree_edges = [(i, j, "r" if t == "r" else "n") for (i, j, t) in edges]
    e = {r: min_repair_trees(N, tree_edges, r) for r in range(N)}
    ev = {r: v for r, v in e.items() if v is not None}
    if 0 not in ev:
        return None, None
    m = min(ev.values())
    return ev[0] - m, sum(1 for v in ev.values() if v == m)


if __name__ == "__main__":
    stats = {"tested": 0, "no_rho": 0, "rho0": 0, "no_threshold": 0}
    rows = []
    for trial in range(400):
        edges = gen()
        rho, ndom = dominant_count(edges)
        if rho is None:
            stats["no_rho"] += 1
            continue
        if rho == 0:
            stats["rho0"] += 1
            continue
        ps = [R.threshold(N, edges, T) for T in TS]
        if any(p is None for p in ps):
            stats["no_threshold"] += 1
            continue
        stats["tested"] += 1
        x = np.log(np.array(TS, float))
        y = np.log(np.array(ps))
        loc = -(y[1:] - y[:-1]) / (x[1:] - x[:-1])
        dev = abs(loc[-1] - 1.0 / rho)
        rows.append(
            {"trial": trial, "rho": rho, "ndom": ndom, "loc": loc, "dev": dev, "edges": edges}
        )
    print("stats:", stats)
    viol = [r for r in rows if r["dev"] > 0.10]
    print(f"graphs with threshold and rho>0: {len(rows)}; violations (dev > 0.10): {len(viol)}")
    by_ndom = {}
    for r in rows:
        by_ndom.setdefault((r["rho"], r["ndom"]), []).append(r["dev"])
    for k in sorted(by_ndom):
        v = by_ndom[k]
        print(
            f"  (rho, dominant count) = {k}: n={len(v)}, max dev={max(v):.3f}, median dev={np.median(v):.3f}"
        )
    for r in sorted(viol, key=lambda r: -r["dev"])[:8]:
        print(
            f"  trial {r['trial']}: rho={r['rho']} ndom={r['ndom']} local={np.round(r['loc'], 3)} dev={r['dev']:.3f} edges={r['edges']}"
        )
