"""Critical horizon for the concentration law (02.12.2026).

Question: for which horizons T does the best repair split (r1, r2 = s - r1) differ from
full concentration (r2 = 0)?  Float arithmetic (numpy), scan over a grid of splits.
Exact confirmation of boundary cases is done separately with Fractions (hankel_exact.matrix).

Run:  python horizon_threshold.py
"""

import numpy as np
from fractions import Fraction as F

from hankel_exact import matrix, idx


def fmax_float(K, P, T):
    """Max over open-loop words of length T of expected cumulative reward from G_0 (full repair)."""
    d0, eta, e0, r1, r2 = P
    n = 3 * (K + 1)
    M0 = np.array([[float(x) for x in row] for row in matrix(K, True, (d0, eta, e0, r1, r2), 0)])
    M1 = np.array([[float(x) for x in row] for row in matrix(K, True, (d0, eta, e0, r1, r2), 1)])
    c = np.zeros(n)
    for k in range(K + 1):
        c[idx(k, 0)] = 1.0
    x0 = np.zeros(n)
    x0[idx(0, 0)] = 1.0
    best = -np.inf
    stack = [(x0, 0, 0.0)]
    while stack:
        x, depth, acc = stack.pop()
        if depth == T:
            best = max(best, acc)
            continue
        for M in (M0, M1):
            y = M @ x
            stack.append((y, depth + 1, acc + float(c @ y)))
    return best


def scan(K, d0, eta, e0, s, Ts, grid_n=8):
    splits = [s * F(j, grid_n) for j in range(1, grid_n + 1)]  # r1 in (0, s]
    out = {}
    for T in Ts:
        vals = {}
        for r1 in splits:
            r2 = s - r1
            P = (d0, eta, e0, r1, r2)
            vals[r1] = fmax_float(K, P, T)
        best_r1 = max(vals, key=lambda t: vals[t])
        conc = vals[s]
        out[T] = (best_r1, vals[best_r1], conc)
    return out


if __name__ == "__main__":
    d0, eta = F(1, 5), F(1, 10)
    Ts = [2, 4, 6, 8, 10, 12]
    for K in (2,):
        for s in (F(5, 6), F(1, 2)):
            for e0 in (F(1, 10), F(3, 10), F(3, 5)):
                res = scan(K, d0, eta, e0, s, Ts)
                line = " ".join(
                    f"T{T}:best_r1={str(v[0])}{'(conc)' if v[0] == s else ''} gain={v[1] - v[2]:+.4f}"
                    for T, v in res.items()
                )
                print(f"K={K} s={s} e0={e0}: {line}")
