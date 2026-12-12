"""Test H1 on the targeted rho=2 sample: relaxation exponent gamma per graph (02.12.2026).

For each graph in traps_targeted_rows_101.json: gamma = -slope of log tau(p) vs log p over p in [1e-5, 1e-3].
H1 (gamma/rho > 1 => violation, rho = 2): predicts violation iff gamma > 2. Compare with the labels
(violation: local threshold exponent > 0.75). Note: the targeted generator enforces a damage edge from G.
"""

import json

import numpy as np

import traps_random as R

rows = json.load(open("traps_targeted_rows_101.json", encoding="utf-8"))
rows = [r for r in rows if abs(r["loc"] - 0.5) < 0.1 or r["loc"] > 0.75]
ps = np.logspace(-5, -3, 9)
res = []
for r in rows:
    n = r["n"]
    edges = [(int(i), int(j), t) for (i, j, t) in r["edges"]]
    taus = []
    ok = True
    for p in ps:
        P = R.build(n, edges, p, True)
        if P is None:
            ok = False
            break
        w = sorted(np.abs(np.linalg.eigvals(P)), reverse=True)
        taus.append(1.0 / max(1 - w[1], 1e-15))
    if not ok:
        continue
    gamma = -float(np.polyfit(np.log(ps), np.log(taus), 1)[0])
    res.append((r["loc"] > 0.75, gamma))

viol = np.array([g for v, g in res if v])
stat = np.array([g for v, g in res if not v])
print(f"graphs {len(res)}: violating {len(viol)}, stationary {len(stat)}")
print(
    f"gamma violating: median {np.median(viol):.3f} [IQR {np.percentile(viol, 25):.3f}-{np.percentile(viol, 75):.3f}]"
)
print(
    f"gamma stationary: median {np.median(stat):.3f} [IQR {np.percentile(stat, 25):.3f}-{np.percentile(stat, 75):.3f}]"
)
pred = np.array([g > 2 for _, g in res])
lab = np.array([v for v, _ in res])
print(
    f"H1 rule gamma > 2 (rho=2): accuracy {np.mean(pred == lab):.3f}; base {max(lab.mean(), 1 - lab.mean()):.3f}"
)
print(
    f"violations with gamma > 2: {np.mean(viol > 2):.3f}; stationary with gamma > 2: {np.mean(stat > 2):.3f}"
)
