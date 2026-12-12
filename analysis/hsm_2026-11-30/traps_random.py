"""Power-law violations for the diagnostic threshold on random graphs with several traps (01.12.2026).

Graph (n states, G = 0). Edge types:
  'n' : natural, present in both policies, weight 0.3
  'd' : diagnosis-only damage, weight 0.2 (present only in the diagnosing policy; costs no p)
  'r' : diagnosis-only repair, weight p (present only in the diagnosing policy)
F(T; p) = sum_{t=1..T} [P_full(G_t) - P_nat(G_t)];  p*(T) = root in (0, 0.3] (if it exists).
rho = e_G - min_r e_r, e_r = min over in-trees rooted at r of the number of 'r' edges ('n','d' free).
Prediction: log p*(T) ~ -(1/rho) log T. A graph is a violation if the last local exponent deviates
from 1/rho by more than 0.15. Graphs are generated with a spanning in-tree to G plus random extras.
"""

import numpy as np

from structural_exponent import min_repair_trees

NAT, DAM = 0.3, 0.2
rng = np.random.default_rng(11)
P_MAX = 0.3


def build(n, edges, p, diag):
    P = np.zeros((n, n))
    for i, j, typ in edges:
        if typ == "n":
            P[i, j] += NAT
        elif diag and typ == "d":
            P[i, j] += DAM
        elif diag and typ == "r":
            P[i, j] += p
    for i in range(n):
        s = P[i].sum()
        if s > 1 + 1e-12:
            return None
        P[i, i] = 1 - s
    return P


def F(n, edges, p, T):
    Pf = build(n, edges, p, True)
    Pn = build(n, edges, p, False)
    if Pf is None or Pn is None:
        return None
    vf = np.zeros(n)
    vf[0] = 1.0
    vn = vf.copy()
    tot = 0.0
    for _ in range(T):
        vf = vf @ Pf
        vn = vn @ Pn
        tot += vf[0] - vn[0]
    return tot


def threshold(n, edges, T):
    lo, hi = 1e-9, P_MAX
    flo = F(n, edges, lo, T)
    fhi = F(n, edges, hi, T)
    if flo is None or fhi is None or (flo > 0) == (fhi > 0):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        fm = F(n, edges, mid, T)
        if fm is None:
            return None
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2


def rho_of(n, edges):
    tree_edges = [(i, j, "r" if t == "r" else "n") for (i, j, t) in edges]
    e = {r: min_repair_trees(n, tree_edges, r) for r in range(n)}
    ev = {r: v for r, v in e.items() if v is not None}
    if 0 not in ev:
        return None
    return ev[0] - min(ev.values())


def random_graph(n):
    order = [0] + list(rng.permutation(np.arange(1, n)))
    edges = {}
    for idx in range(1, n):
        i = order[idx]
        parent = order[rng.integers(0, idx)]
        edges[(i, parent)] = str(rng.choice(["n", "d", "r"], p=[0.3, 0.2, 0.5]))
    out = {i: sum(1 for (a, _) in edges if a == i) for i in range(n)}
    for _ in range(n):
        i, j = rng.integers(0, n, size=2)
        if i == j or out[i] >= 2 or (i, j) in edges:
            continue
        edges[(i, j)] = str(rng.choice(["n", "d", "r"], p=[0.3, 0.2, 0.5]))
        out[i] += 1
    return [(i, j, t) for (i, j), t in edges.items()]


if __name__ == "__main__":
    n = 4
    results = []
    counts = {"no_rho": 0, "rho0": 0, "no_threshold": 0}
    for trial in range(400):
        edges = random_graph(n)
        rho = rho_of(n, edges)
        if rho is None:
            counts["no_rho"] += 1
            continue
        if rho == 0:
            counts["rho0"] += 1
            continue
        Ts = [200, 800, 3200]
        ps = [threshold(n, edges, T) for T in Ts]
        if any(p is None for p in ps):
            counts["no_threshold"] += 1
            continue
        x = np.log(np.array(Ts, float))
        y = np.log(np.array(ps))
        loc = -(y[1:] - y[:-1]) / (x[1:] - x[:-1])
        target = 1.0 / rho
        dev = abs(loc[-1] - target)
        results.append(
            (
                trial,
                rho,
                round(target, 3),
                [round(float(l), 3) for l in loc],
                round(float(dev), 3),
                edges,
            )
        )
    print(f"skipped: {counts}")
    print(f"graphs with a threshold at all T and rho>0: {len(results)}")
    bad = [r for r in results if r[4] > 0.15]
    print(f"violations (|last local exponent - 1/rho| > 0.15): {len(bad)}")
    for r in bad[:10]:
        print("  trial", r[0], "rho", r[1], "1/rho", r[2], "local", r[3], "edges", r[5])
    good = [r for r in results if r[4] <= 0.15]
    print(
        f"matching graphs: {len(good)}; max deviation among them: {max((r[4] for r in good), default=0):.3f}"
    )
