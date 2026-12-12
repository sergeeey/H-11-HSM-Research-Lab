"""Consistency check: finite-T deficit vs fundamental-matrix infinite-horizon deficit (02.12.2026).
Compares, for trap220 at p = 4.3e-5 (threshold at T=400):
  (a) direct sums: S_fin(T) = sum_{t<=T} N^t(G,G), C_fin(T) = sum_{t<=T} (P^t(G,G) - pi), D_fin = S_fin - C_fin
  (b) the same with T = 20000 (direct) and the fundamental-matrix value Z(G,G) - (1 - pi).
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
p = 4.3e-5
Pf = R.build(n, edges, p, True)
Pn = R.build(n, edges, p, False)
pi = stationary(Pf)
print("pi_G =", pi[0])
for T in (400, 20000):
    v = np.zeros(n)
    v[0] = 1.0
    w = np.zeros(n)
    w[0] = 1.0
    Sf = Cf = 0.0
    for _ in range(T):
        v = v @ Pf
        w = w @ Pn
        Sf += w[0]
        Cf += v[0] - pi[0]
    print(f"T={T}: S_fin={Sf:.6f}, C_fin={Cf:.6f}, D_fin=S-C={Sf - Cf:.6f}")
I = np.eye(n)
Pi = np.outer(np.ones(n), pi)
Z = np.linalg.inv(I - Pf + Pi) - Pi
print("fundamental-matrix C_inf = Z(G,G) - (1-pi) =", Z[0, 0] - (1 - pi[0]))
