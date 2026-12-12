"""Check of the exponent theorem for the k-level chain (01.12.2026).

Claimed:
  L1: pi_G(p) ~ K_k p^k,  K_k = ((1-d)/d)^(k-1) / (q + d - q d)      (top level absorbs naturally)
  L2: second eigenvalue modulus -> 1 - d  (k >= 2)
  L3: R'(p) = sum_{t>=1} (P(G_t) - pi_G) bounded, limit R'_0
  Consequence: T * p*(T)^k -> (S_N - R'_0) / K_k,  S_N = sum_{t>=1} (1-d)^t = (1-d)/d.
Checks the limit numerically against the exact threshold from temporal_kstate_scaling.threshold.
"""

import numpy as np

from exponent_lemmas import build, stationary, transient_sum
from temporal_kstate_scaling import threshold

d, q = 0.1, 0.2
SN = (1 - d) / d
for k in (1, 2, 3):
    K = ((1 - d) / d) ** (k - 1) / (q + d - q * d)
    # L1 at small p
    pL = 1e-4
    ratio = stationary(build(k, pL, d, q))[0] / pL**k
    # L3 limit (small p)
    R0 = transient_sum(build(k, 1e-4, d, q), T=6000)
    C = (SN - R0) / K
    print(
        f"k={k}: K_k claimed={K:.4f}, pi_G/p^k at p=1e-4 = {ratio:.4f}; R0={R0:.4f}; predicted limit (S_N-R0)/K_k = {C:.6f}"
    )
    for T in (400, 1600, 3200):
        pst = threshold(k, T, d, q)
        print(f"   T={T}: T*p*^k = {T * pst**k:.6f}   (predicted limit {C:.6f})")
    if k >= 2:
        # L2
        w = np.linalg.eigvals(build(k, 1e-4, d, q))
        w = sorted(w, key=lambda z: -abs(z))
        print(
            f"   second eigenvalue modulus at p=1e-4: {abs(w[1]):.5f} (claimed 1-d = {1 - d:.5f})"
        )
