"""Classify rho1=2 graphs: which structural features separate exponent 1/2 (stationary law) from exponent 1 (violation).

Regenerates the bigger-generator sample (seed 11, same as traps_bigger.py / traps_two_level.py), keeps graphs with
rho1 = 2 that pass the screen and have a threshold at T in (100, 400, 1000), and records features:
  f_ndom      : number of states at the minimal tree exponent
  f_levels    : number of distinct tree exponents
  f_rho2      : e_G - second distinct level (if exists)
  f_gdirect   : G has a damage ('d') edge to a dominant state
  f_nat_in_dom: a dominant state is entered by a natural ('n') edge from a non-dominant state
  f_e_mid     : number of states with e = e_G - 1 (intermediate level)
  f_n         : number of states
  f_gout      : out-degree of G
Violation: local exponent (400->1000) > 0.75 (i.e. close to 1, not 0.5).
Prints a table and, for each feature, the violation rate by value.
"""

from collections import defaultdict

import numpy as np

import traps_bigger as B
import traps_random as R
from structural_exponent import min_repair_trees

B.rng = np.random.default_rng(11)
TS = B.TS
rows = []
for trial in range(4000):
    n = int(B.rng.choice([4, 5, 6]))
    edges = B.gen(n)
    tree_edges = [(i, j, "r" if t == "r" else "n") for (i, j, t) in edges]
    e = {r: min_repair_trees(n, tree_edges, r) for r in range(n)}
    ev = {r: v for r, v in e.items() if v is not None}
    if 0 not in ev:
        continue
    rho1 = ev[0] - min(ev.values())
    if rho1 != 2:
        continue
    if not B.screen(n, edges):
        continue
    ps = [R.threshold(n, edges, T) for T in TS]
    if any(p is None for p in ps):
        continue
    x = np.log(np.array(TS, float))
    y = np.log(np.array(ps))
    loc = float(-(y[1:] - y[:-1])[-1] / (x[1:] - x[:-1])[-1])
    m = min(ev.values())
    dom = [r for r in ev if ev[r] == m]
    levels = sorted(set(ev.values()))
    rho2 = ev[0] - levels[1] if len(levels) > 1 else None
    gdirect = any(i == 0 and t == "d" and ev.get(j, -1) == m for (i, j, t) in edges)
    nat_in_dom = any(j in dom and t == "n" and ev.get(i, 10**9) > m for (i, j, t) in edges)
    feats = {
        "f_ndom": len(dom),
        "f_levels": len(levels),
        "f_rho2": rho2,
        "f_gdirect": gdirect,
        "f_nat_in_dom": nat_in_dom,
        "f_e_mid": sum(1 for r in ev if ev[r] == ev[0] - 1),
        "f_n": n,
        "f_gout": sum(1 for (i, j, t) in edges if i == 0),
    }
    rows.append((trial, loc, feats))

print("rho1=2 analysed graphs:", len(rows))
viol = [r for r in rows if r[1] > 0.75]
ok = [r for r in rows if r[1] <= 0.75]
print(f"violations (local > 0.75): {len(viol)}; matching 1/2: {len(ok)}")
keys = rows[0][2].keys() if rows else []
for k in keys:
    buckets = defaultdict(lambda: [0, 0])
    for trial, loc, f in rows:
        buckets[f[k]][0] += 1
        buckets[f[k]][1] += loc > 0.75
    summary = {
        str(v): f"{b[1]}/{b[0]} violate"
        for v, b in sorted(buckets.items(), key=lambda kv: str(kv[0]))
    }
    print(f"{k}: {summary}")
