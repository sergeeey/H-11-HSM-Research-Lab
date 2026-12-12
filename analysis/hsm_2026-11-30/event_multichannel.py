"""Multi-channel first-return limit and the structural condition for event observability (02.12.2026).
Chain (states G, D1, D2, D3), s = 0.5:
  G->G s, G->D1 (1-s)
  D1->G a p ; D1->D2 b1 p ; D1->D3 b2 p ; D1 stays
  D2->D1 g2 p^2 ; D3->D1 g3 p^2 (deep returns, second order)
Event: first return to G within T = u/p after leaving G (start at D1).
Prediction: Q(u) = A/(A+B) (1 - exp(-(A+B) u)), A = a, B = b1 + b2 (pool exit rates, first order in p).
Deep rates g2, g3 must not enter Q (structural insensitivity).
"""

import numpy as np

s = 0.5


def P(p, a, b1, b2, g2, g3):
    M = np.zeros((4, 4))
    M[0, 0] = s
    M[0, 1] = 1 - s
    M[1, 0] = a * p
    M[1, 2] = b1 * p
    M[1, 3] = b2 * p
    M[2, 1] = g2 * p * p
    M[3, 1] = g3 * p * p
    for i in range(4):
        M[i, i] = 1 - M[i].sum() + M[i, i]
    return M


def Q_exact(p, T, a, b1, b2, g2, g3):
    M = P(p, a, b1, b2, g2, g3)
    v = np.array([0.0, 1.0, 0.0, 0.0])
    hit = 0.0
    Mt = M.copy()
    Mt[:, 0] = 0.0  # absorb at G (remove return mass)
    for _ in range(T):
        new = v @ M
        hit += new[0]
        v = new.copy()
        v[0] = 0.0
    return hit


def Q_limit(u, a, b1, b2):
    A = a
    B = b1 + b2
    return A / (A + B) * (1 - np.exp(-(A + B) * u))


p = 1e-4
T = int(round(1.0 / p))
print("(M1) multi-channel limit vs exact (u=1):")
for a, b1, b2, g2, g3 in [
    (1.0, 1.0, 0.5, 1.0, 1.0),
    (1.0, 0.5, 1.5, 2.0, 0.5),
    (2.0, 1.0, 1.0, 1.0, 3.0),
]:
    qe = Q_exact(p, T, a, b1, b2, g2, g3)
    ql = Q_limit(1.0, a, b1, b2)
    print(
        f"   a={a}, b1={b1}, b2={b2}, g2={g2}, g3={g3}: exact={qe:.7f}, limit={ql:.7f}, diff={qe - ql:+.2e}"
    )

print(
    "(M2) structural insensitivity: changing deep rates g2,g3 leaves Q unchanged (exact, p=1e-4):"
)
base = Q_exact(p, T, 1.0, 1.0, 0.5, 1.0, 1.0)
for g2, g3 in [(2.0, 1.0), (1.0, 5.0), (3.0, 3.0)]:
    print(f"   g2={g2}, g3={g3}: Q={Q_exact(p, T, 1.0, 1.0, 0.5, g2, g3):.7f} (base {base:.7f})")

print(
    "(M3) sensitivity to pool-exit rate b1 (first order) vs deep rate g2 (second order), finite p:"
)
for pp in (1e-2, 1e-3):
    TT = int(round(1.0 / pp))
    d_b1 = Q_exact(pp, TT, 1.0, 1.2, 0.5, 1.0, 1.0) - Q_exact(pp, TT, 1.0, 1.0, 0.5, 1.0, 1.0)
    d_g2 = Q_exact(pp, TT, 1.0, 1.0, 0.5, 1.2, 1.0) - Q_exact(pp, TT, 1.0, 1.0, 0.5, 1.0, 1.0)
    print(f"   p={pp}: dQ/d(b1 by 0.2) = {d_b1:+.3e}; dQ/d(g2 by 0.2) = {d_g2:+.3e}")
