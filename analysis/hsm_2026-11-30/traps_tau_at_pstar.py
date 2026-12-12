"""Relaxation time at the threshold p*(T) for the targeted sample (01.12.2026).

For each graph (traps_targeted_rows_101.json, labels: violation if local exponent > 0.75):
  p* = threshold at T = 1000 (bisection, 40 steps);
  tau* = 1 / (1 - |lambda_2(P_full(p*))|), the slowest relaxation time at the threshold.
Test: compare tau*/T across the two groups; scan the cut c in 'violation iff tau* > c*T' for the best accuracy.
"""

import json

import numpy as np

import traps_random as R

T = 1000
rows = json.load(open("traps_targeted_rows_101.json", encoding="utf-8"))
rows = [r for r in rows if abs(r["loc"] - 0.5) < 0.1 or r["loc"] > 0.75]


def threshold40(n, edges, T):
    lo, hi = 1e-9, 0.3
    flo = R.F(n, edges, lo, T)
    fhi = R.F(n, edges, hi, T)
    if flo is None or fhi is None or (flo > 0) == (fhi > 0):
        return None
    for _ in range(40):
        mid = (lo + hi) / 2
        fm = R.F(n, edges, mid, T)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2


out = []
for r in rows:
    n = r["n"]
    edges = [(int(i), int(j), t) for (i, j, t) in r["edges"]]
    p = threshold40(n, edges, T)
    if p is None:
        continue
    P = R.build(n, edges, p, True)
    if P is None:
        continue
    w = sorted(np.abs(np.linalg.eigvals(P)), reverse=True)
    tau = 1.0 / max(1 - w[1], 1e-15)
    out.append({"viol": r["loc"] > 0.75, "pstar": p, "tau": tau, "loc": r["loc"]})

viol = np.array([o["tau"] for o in out if o["viol"]])
stat = np.array([o["tau"] for o in out if not o["viol"]])
print(f"graphs: {len(out)} (violating {len(viol)}, stationary {len(stat)})")
print(
    f"tau* / T: violating median {np.median(viol) / T:.3f} [IQR {np.percentile(viol, 25) / T:.3f}-{np.percentile(viol, 75) / T:.3f}]; "
    f"stationary median {np.median(stat) / T:.3f} [IQR {np.percentile(stat, 25) / T:.3f}-{np.percentile(stat, 75) / T:.3f}]"
)
best = (0, None)
for c in np.linspace(0.05, 5, 200):
    pred_v = np.array([o["tau"] > c * T for o in out])
    truth = np.array([o["viol"] for o in out])
    acc = np.mean(pred_v == truth)
    if acc > best[0]:
        best = (acc, c)
base = max(np.mean([o["viol"] for o in out]), 1 - np.mean([o["viol"] for o in out]))
print(
    f"best cut c (violation iff tau* > c*T): c={best[1]:.3f}, accuracy={best[0]:.3f}; base rate {base:.3f}"
)
