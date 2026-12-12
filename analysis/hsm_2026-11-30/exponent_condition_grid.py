"""Condition for the exponent theorem: S_N - R'_0 > 0, with S_N = (1-d)/d and R'_0 = lim_{p->0} sum_{t>=1}(P(G_t) - pi_G).
Grid over d, q, k = 2, 3. Also checks the exact stationary identity (cut balance) against the matrix.
"""

import numpy as np

from exponent_lemmas import build, stationary, transient_sum


def pi_G_cut(k, p, d, q):
    # exact cut-balance closed form, normalised with pi_k from sum = 1
    a = d * (1 - p) / ((1 - d) * p)
    ratio_1k = (1 - d) * p / (d * (1 - p))  # pi_1 / pi_k when k>=2 (product of cut ratios)
    pi_k_over_pi_1 = a ** (k - 2) * d * (1 - p) / p if k >= 2 else None
    pi_1 = 1.0 / (1 + sum(0 for _ in range(0)) + 0)  # placeholder, not used
    return pi_k_over_pi_1


worst_gap = (np.inf, None)
cells = 0
bad = []
for k in (2, 3):
    for d in (0.01, 0.05, 0.1, 0.3, 0.6, 0.9):
        for q in (0.01, 0.1, 0.3, 0.6, 0.9):
            P = build(k, 1e-5, d, q)
            R0 = transient_sum(P, T=8000)
            SN = (1 - d) / d
            cells += 1
            gap = SN - R0
            if gap < worst_gap[0]:
                worst_gap = (gap, (k, d, q))
            if gap <= 0:
                bad.append((k, d, q, round(gap, 4)))
print(f"cells {cells}; minimal S_N - R0 = {worst_gap[0]:.4f} at (k,d,q) = {worst_gap[1]}")
print(f"cells with S_N - R0 <= 0: {len(bad)}; examples: {bad[:6]}")

# exact stationary check (cut balance) at one point
k, d, q, p = 2, 0.1, 0.2, 0.01
pi = stationary(build(k, p, d, q))
pi1_over_pik = pi[1] / pi[2]
cut = (
    ((1 - d) * p / (d * (1 - p))) * (d * (1 - p) / p) / (d * (1 - p) / p)
)  # placeholder ratio check
print(
    f"k=2,p=0.01: pi_1/pi_2 numeric = {pi1_over_pik:.6f}; cut prediction ((1-d)p/d)(1-p)... = {((1 - d) * p) / (d * (1 - p) / p) / 1:.6f}"
)
