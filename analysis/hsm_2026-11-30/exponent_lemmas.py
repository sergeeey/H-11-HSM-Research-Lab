"""Lemmas for the exponent 1/k of the diagnostic threshold (01.12.2026).

Always-chain P = N @ Dg (k damage levels), as in temporal_kstate_scaling.py:
  N: G->D1 (d); Di->D(i+1) (d) for i<k; Dk stays under natural degradation (absorbing naturally).
  Dg: G->D1 (q); Di->D(i-1) (p) for i>=1; Di stays (1-p).
Checks:
 L1: stationary pi_G(p) / p^k -> K_k as p -> 0; compare with the cut-balance candidate
     K_k = (1-d)^{k-1} * (1-d) / (d^{k-1} * (q + d - q*d))   (k >= 2), exact k=1 value 1/(q+d-q*d).
 L2: second-largest modulus eigenvalue of P as p -> 0 (bounded away from 1?).
 L3: transient sum R(p) = sum_t (P(G_t) - pi_G) converges and stays bounded as p -> 0.
"""

import numpy as np


def build(k, p, d, q):
    n = k + 1
    N = np.zeros((n, n))
    N[0, 0], N[0, 1] = 1 - d, d
    for i in range(1, k):
        N[i, i], N[i, i + 1] = 1 - d, d
    N[k, k] = 1.0
    Dg = np.zeros((n, n))
    Dg[0, 0], Dg[0, 1] = 1 - q, q
    for i in range(1, n):
        Dg[i, i - 1], Dg[i, i] = p, 1 - p
    return N @ Dg


def stationary(P):
    w, v = np.linalg.eig(P.T)
    i = np.argmin(np.abs(w - 1))
    pi = np.real(v[:, i])
    pi = pi / pi.sum()
    return pi


def second_modulus(P):
    w = np.linalg.eigvals(P)
    w = sorted(w, key=lambda z: -abs(z))
    return abs(w[1])


def transient_sum(P, p_unused=None, T=4000):
    n = P.shape[0]
    pi = stationary(P)
    v = np.zeros(n)
    v[0] = 1.0
    s = 0.0
    for t in range(1, T + 1):
        v = v @ P
        s += v[0] - pi[0]
    return s


if __name__ == "__main__":
    d, q = 0.1, 0.2
    print("L1: pi_G / p^k as p -> 0 vs candidate")
    for k in (1, 2, 3):
        cand = (1 - d) ** k / (d ** (k - 1) * (q + d - q * d)) if k >= 2 else 1 / (q + d - q * d)
        row = []
        for p in (1e-2, 3e-3, 1e-3, 3e-4):
            P = build(k, p, d, q)
            pi = stationary(P)
            row.append((p, pi[0] / p**k))
        print(f"   k={k}: ratios {[(pp, round(r, 5)) for pp, r in row]}; candidate K_k={cand:.5f}")

    print("L2: second eigenvalue modulus as p -> 0")
    for k in (1, 2, 3):
        vals = [(p, round(second_modulus(build(k, p, d, q)), 5)) for p in (1e-1, 1e-2, 1e-3, 1e-4)]
        print(f"   k={k}: {vals}")

    print("L3: transient sum R(p) = sum_t (P(G_t) - pi_G) as p -> 0")
    for k in (1, 2, 3):
        vals = [(p, round(transient_sum(build(k, p, d, q)), 5)) for p in (1e-1, 1e-2, 1e-3)]
        print(f"   k={k}: {vals}")
