"""Independent check of the Wolfram-based claims (02.12.2026).
Chain P(p) = [[1/2,1/2,0],[p,1-2p,p],[0,p^2,1-p^2]] (states G, D1, D2), baseline N(G,G) = 0.6 (d = 0.4, no repair).
F(T,p) = sum_{t=1..T} [P^t(G,G) - 0.6^t].
Checks: (1) pi_G(p) = 2p^2/(1+p+2p^2); (2) roots p*(T) for T = 100, 1000, 10000 vs the quoted values;
(3) F(T, x/T) vs the claimed limit -1/2 + 2(1 - exp(-x)); (4) p*(T)*T vs ln(4/3).
"""

import math

import numpy as np


def P(p):
    return np.array([[0.5, 0.5, 0.0], [p, 1 - 2 * p, p], [0.0, p * p, 1 - p * p]])


def F(T, p):
    M = P(p)
    v = np.array([1.0, 0.0, 0.0])
    s = 0.0
    nat = 0.0
    for t in range(1, T + 1):
        v = v @ M
        nat += 0.6**t
        s += v[0]
    return s - nat


def root(T):
    lo, hi = 1e-12, 0.5
    flo = F(T, lo)
    assert (F(T, hi) > 0) != (flo > 0), "no sign change"
    for _ in range(200):
        mid = (lo + hi) / 2
        fm = F(T, mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2


# (1) stationary law
for p in (0.1, 0.01, 0.003):
    M = P(p)
    w, v = np.linalg.eig(M.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    pi /= pi.sum()
    print(f"p={p}: pi_G numeric={pi[0]:.12g}, closed form={2 * p * p / (1 + p + 2 * p * p):.12g}")

# (2) roots
quoted = {100: 0.00297882638925865, 1000: 0.00028867125885592, 10000: 0.00002877806922302}
for T, q in quoted.items():
    r = root(T)
    print(f"T={T}: p* numeric={r:.14g}, quoted={q:.14g}, diff={r - q:.2e}, p*T={r * T:.8f}")
print("ln(4/3) =", math.log(4 / 3))

# (3) limit of F(T, x/T)
for x in (0.5, 1.0, 2.0):
    claim = -0.5 + 2 * (1 - math.exp(-x))
    vals = [(T, F(T, x / T)) for T in (1000, 10000, 100000)]
    print(f"x={x}: claim={claim:.8f}; " + "; ".join(f"T={T}: {v:.8f}" for T, v in vals))
