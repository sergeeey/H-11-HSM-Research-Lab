"""Do earlier rho=2 violators (exponent ~1) follow the transient scaling law p* ~ u*/T? (02.12.2026)
For three violating graphs from traps_targeted_rows_101.json: p*(T) at T = 1000, 4000, 16000 and the
product p*(T)*T; also T*pi(p*) (stationary term) to see whether the stationary balance is negligible.
"""

import json

import numpy as np

import traps_random as R

rows = json.load(open("traps_targeted_rows_101.json", encoding="utf-8"))
viol = [r for r in rows if r["loc"] > 0.75][:3]


def pi_G(n, edges, p):
    P = R.build(n, edges, p, True)
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    return pi[0] / pi.sum()


for k, r in enumerate(viol):
    n = r["n"]
    edges = [(int(i), int(j), t) for (i, j, t) in r["edges"]]
    out = []
    for T in (1000, 4000, 16000):
        p = R.threshold(n, edges, T)
        if p is None:
            out.append((T, None))
            continue
        out.append((T, round(p, 9), round(p * T, 5), round(T * pi_G(n, edges, p), 5)))
    print(f"violator {k} (n={n}, local={r['loc']:.3f}):", out)
