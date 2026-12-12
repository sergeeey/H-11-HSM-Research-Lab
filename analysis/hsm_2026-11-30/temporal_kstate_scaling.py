"""Conjecture test: scaling exponent alpha_k of the threshold p*(T) ~ T^(-alpha_k) for a chain of
k damage levels (k = 1: two-state model; k = 2: three-state model with alpha ~ 0.5).

Model with k damage levels D1..Dk plus G (k+1 states):
  natural degradation (both policies): G -> D1 w.p. d; Di -> D(i+1) w.p. d for i < k.
  diagnosis (always-policy, after degradation): G -> D1 w.p. q; Di -> D(i-1) w.p. p for i >= 1
    (one-level repair per diagnosis step; D1 -> G w.p. p).
  F(T;p) = sum_t [P_always(G_t) - P_never(G_t)],  root p*(T) in (0,1].
Conjecture to test: alpha_k = 1/k (local exponents of log p* vs log T for large T).
Note: for k = 1 this gives the two-state model with the law p*(T) ~ C/T (C = q(1-d)/d).
Local exponents are a lower-quality estimate; we report the last two local slopes.
"""

import math

import numpy as np


def build(k, p, d, q, diagnose):
    n = k + 1
    N = np.zeros((n, n))
    N[0, 0], N[0, 1] = 1 - d, d
    for i in range(1, k):
        N[i, i], N[i, i + 1] = 1 - d, d
    N[k, k] = 1.0
    if not diagnose:
        return N
    Dg = np.zeros((n, n))
    Dg[0, 0], Dg[0, 1] = 1 - q, q
    for i in range(1, n):
        Dg[i, i - 1], Dg[i, i] = p, 1 - p
    return N @ Dg


def F(k, T, p, d, q):
    Pa = build(k, p, d, q, True)
    Pn = build(k, p, d, q, False)
    va = np.zeros(k + 1)
    va[0] = 1.0
    vn = va.copy()
    tot = 0.0
    for _ in range(T):
        va = va @ Pa
        vn = vn @ Pn
        tot += va[0] - vn[0]
    return tot


def threshold(k, T, d, q):
    lo, hi = 1e-12, 1.0
    flo, fhi = F(k, T, lo, d, q), F(k, T, hi, d, q)
    if (flo > 0) == (fhi > 0):
        return None
    for _ in range(100):
        mid = (lo + hi) / 2
        fm = F(k, T, mid, d, q)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2


if __name__ == "__main__":
    d, q = 0.1, 0.2
    Ts = [200, 400, 800, 1600, 3200]
    for k in (1, 2, 3):
        ps = [threshold(k, T, d, q) for T in Ts]
        if any(s is None for s in ps):
            print(f"k={k}: threshold missing for some T: {ps}")
            continue
        x = np.log(np.array(Ts, dtype=float))
        y = np.log(np.array(ps))
        loc = -(y[1:] - y[:-1]) / (x[1:] - x[:-1])
        print(
            f"k={k} (conjecture alpha=1/k={1 / k:.3f}): p*={[round(s, 6) for s in ps]}; local exponents={[round(a, 4) for a in loc]}"
        )
