"""Test the relaxation-time hypothesis on the targeted sample (01.12.2026).

Hypothesis: the stationary law (exponent 1/rho) holds when the slowest relaxation time 1/(1 - |lambda_2(p)|)
is short compared with the horizon at the threshold; violations (exponent 1) occur when it is long.
For each graph of traps_targeted_rows_101.json we compute lambda_2 of the diagnosing matrix at p = 1e-3 and
p = 1e-4 and the relaxation time tau = 1/(1 - |lambda_2|). We compare tau with the horizon T = 1000 and report
the separation between violating and stationary graphs.
"""

import json

import numpy as np

import traps_random as R

rows = json.load(open("traps_targeted_rows_101.json", encoding="utf-8"))
rows = [r for r in rows if abs(r["loc"] - 0.5) < 0.1 or r["loc"] > 0.75]

out = []
for r in rows:
    n = r["n"]
    edges = [(int(i), int(j), t) for (i, j, t) in r["edges"]]
    taus = []
    for p in (1e-3, 1e-4):
        P = R.build(n, edges, p, True)
        if P is None:
            taus = None
            break
        w = np.linalg.eigvals(P)
        w = sorted(np.abs(w), reverse=True)
        lam2 = w[1]
        taus.append(1.0 / max(1 - lam2, 1e-12))
    if taus is None:
        continue
    out.append({"viol": r["loc"] > 0.75, "tau3": taus[0], "tau4": taus[1], "loc": r["loc"]})

viol = [o for o in out if o["viol"]]
stat = [o for o in out if not o["viol"]]
print(f"graphs: {len(out)} (violating {len(viol)}, stationary {len(stat)})")
for key in ("tau3", "tau4"):
    v = np.array([o[key] for o in viol])
    s = np.array([o[key] for o in stat])
    print(
        f"{key}: violating median {np.median(v):.1f} [IQR {np.percentile(v, 25):.1f}-{np.percentile(v, 75):.1f}]; "
        f"stationary median {np.median(s):.1f} [IQR {np.percentile(s, 25):.1f}-{np.percentile(s, 75):.1f}]"
    )
# threshold separation: fraction of violating with tau > 1000 and stationary with tau > 1000
for key in ("tau3", "tau4"):
    vv = np.mean([o[key] > 1000 for o in viol]) if viol else float("nan")
    ss = np.mean([o[key] > 1000 for o in stat]) if stat else float("nan")
    print(f"{key} > 1000: violating {vv:.2f}, stationary {ss:.2f}")
