"""Mechanism of the exponent-2 violation (trial 220) (01.12.2026).

Compare, for the diagnosing chain (all edges):
  - stationary exponent of pi_G (fit of log pi_G vs log p) against the tree prediction rho = 1;
  - transient sum R'(p) = sum_t (P(G_t) - pi_G) as p -> 0: bounded (power law holds) or growing (violation)?
  - the second eigenvalue modulus of P as p -> 0: approaching 1 would signal a slow mode.
"""

import numpy as np

import traps_random as R
from structural_exponent import min_repair_trees

N = 5
EDGES = [
    (4, 0, "r"),
    (2, 0, "r"),
    (1, 2, "r"),
    (3, 2, "r"),
    (1, 0, "r"),
    (0, 4, "r"),
    (0, 3, "n"),
    (2, 1, "n"),
]

P_list = {}
for p in (1e-2, 1e-3, 1e-4):
    P = R.build(N, EDGES, p, True)
    w, v = np.linalg.eig(P.T)
    i = np.argmin(np.abs(w - 1))
    pi = np.real(v[:, i])
    pi = pi / pi.sum()
    # transient sum from G
    vv = np.zeros(N)
    vv[0] = 1.0
    s = 0.0
    for _ in range(200000):
        vv = vv @ P
        s += vv[0] - pi[0]
        if abs(vv[0] - pi[0]) < 1e-14:
            break
    ev = sorted(np.abs(w), reverse=True)
    P_list[p] = (pi[0], s, ev[1])
    print(f"p={p}: pi_G={pi[0]:.4e}, R(p)={s:.4f}, second eigenvalue modulus={ev[1]:.6f}")

ps = list(P_list)
x = np.log(np.array(ps))
y = np.log(np.array([P_list[p][0] for p in ps]))
print("fitted exponent of pi_G:", round(float(np.polyfit(x, y, 1)[0]), 4))
print("tree prediction rho = 1 (e_G=3, min e=2)")
