"""Reproducibility criterion: protocol-insensitivity of the long-run reward (02.12.2026).

Replaces the ratio rho = Fmin/Fmax (which can fall merely because Fmax grows faster).
Spread per step:  Delta(T) = (Fmax(T) - Fmin(T)) / T.
Average levels:   A_max(T) = Fmax(T)/T,  A_min(T) = Fmin(T)/T.
Criterion (operational): the organization is reproducible in the window [T1, T2] if Delta(T)
does not grow with T, i.e. the protocol (word choice) sensitivity per step is bounded.
Note: Delta(T) -> 0 would mean reproducibility in the strong sense; here we report the trend.

Run:  python spread_criterion.py
"""

from fractions import Fraction as F

import numpy as np

from hankel_exact import matrix, idx


def maxmin_float(K, P, T):
    d0, eta, e0, r1, r2 = P
    n = 3 * (K + 1)
    M0 = np.array([[float(x) for x in row] for row in matrix(K, True, P, 0)])
    M1 = np.array([[float(x) for x in row] for row in matrix(K, True, P, 1)])
    c = np.zeros(n)
    for k in range(K + 1):
        c[idx(k, 0)] = 1.0
    x0 = np.zeros(n)
    x0[idx(0, 0)] = 1.0
    totals = []
    stack = [(x0, 0, 0.0)]
    while stack:
        x, depth, acc = stack.pop()
        if depth == T:
            totals.append(acc)
            continue
        for M in (M0, M1):
            y = M @ x
            stack.append((y, depth + 1, acc + float(c @ y)))
    return max(totals), min(totals)


if __name__ == "__main__":
    K = 2
    d0, eta = F(1, 5), F(1, 10)
    cases = [
        ("s=1/2 e0=3/5, concentrate D1 (r1=1/2)", (d0, eta, F(3, 5), F(1, 2), F(0))),
        ("s=1/2 e0=3/5, deep priority (r1=0)", (d0, eta, F(3, 5), F(0), F(1, 2))),
        ("s=5/6 e0=3/10, concentrate D1", (d0, eta, F(3, 10), F(5, 6), F(0))),
        ("s=5/6 e0=3/10, equal split", (d0, eta, F(3, 10), F(5, 12), F(5, 12))),
    ]
    Ts = [4, 6, 8, 10, 12]
    for label, P in cases:
        print(label)
        for T in Ts:
            fmax, fmin = maxmin_float(K, P, T)
            print(
                f"   T={T:2d} Fmax={fmax:8.4f} Fmin={fmin:8.4f} "
                f"Amax={fmax / T:.4f} Amin={fmin / T:.4f} Delta/T={(fmax - fmin) / T:.4f} rho={fmin / fmax:.4f}"
            )
