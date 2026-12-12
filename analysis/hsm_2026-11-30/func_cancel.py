"""Degenerate first-order balance in the pre-relaxation regime for trap220 (02.12.2026).
Claim to check: for p*T << 1, D_fin(T,p) = S_fin - C_fin ~ T*pi(p) to leading order, so
F(T,p) = T*pi(p) - D_fin(T,p) = O(higher order). Print the ratio D_fin/(T*pi) and F(T,p) for small p.
"""

import numpy as np

import traps_random as R
from func_deficit import stationary

n = 5
edges = [
    (4, 0, "r"),
    (2, 0, "r"),
    (1, 2, "r"),
    (3, 2, "r"),
    (1, 0, "r"),
    (0, 4, "r"),
    (0, 3, "n"),
    (2, 1, "n"),
]
T = 400
for p in (1e-7, 1e-6, 1e-5, 3e-5, 4.3e-5, 1e-4):
    Pf = R.build(n, edges, p, True)
    Pn = R.build(n, edges, p, False)
    pi = stationary(Pf)[0]
    v = np.zeros(n)
    v[0] = 1.0
    w = np.zeros(n)
    w[0] = 1.0
    Sf = Cf = 0.0
    for _ in range(T):
        v = v @ Pf
        w = w @ Pn
        Sf += w[0]
        Cf += v[0] - pi
    D = Sf - Cf
    F = T * pi - D
    print(
        f"p={p:.1e}: pi/p={pi / p:.4f}, D/(T*pi)={D / (T * pi):.5f}, F={F:.4e}, F/p^2={F / p**2:.4e}, F/(pT)={F / (p * T):.4e}"
    )
