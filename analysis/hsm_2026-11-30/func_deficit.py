"""Infinite-horizon transient deficit and the threshold law (02.12.2026).

Balance at threshold (large T): T*pi(p) = D(p), where the transient deficit
  D(p) = S_inf - C_inf(p),  S_inf = sum_{t>=1} N^t(G,G),  C_inf(p) = sum_{t>=1} [P^t(G,G) - pi(p)].
C_inf follows from the fundamental matrix Z = (I - P + Pi)^{-1} - Pi: sum_{t>=0}(P^t - Pi) = Z, so
C_inf = Z(G,G) - (1 - pi). Hypothesis H2': if D(p) ~ b p^delta and pi(p) ~ K p^rho, then
p*(T) ~ (b/(T K))^(1/(rho - delta)), i.e. threshold exponent 1/(rho - delta).
Checks: deficit exponent delta (fit), threshold exponent (measured elsewhere), rho.
"""

import numpy as np

import traps_random as R

GRAPHS = {
    "chain2": (3, [(0, 1, "n"), (0, 1, "d"), (1, 2, "n"), (2, 1, "r"), (1, 0, "r")], 2),
    "chain3": (
        4,
        [(0, 1, "n"), (0, 1, "d"), (1, 2, "n"), (2, 3, "n"), (3, 2, "r"), (2, 1, "r"), (1, 0, "r")],
        3,
    ),
    "two_trap": (
        3,
        [
            (0, 1, "n"),
            (0, 2, "n"),
            (0, 1, "d"),
            (0, 2, "d"),
            (1, 0, "r"),
            (2, 0, "r"),
            (1, 2, "r"),
            (2, 1, "r"),
        ],
        1,
    ),
    "trap220": (
        5,
        [
            (4, 0, "r"),
            (2, 0, "r"),
            (1, 2, "r"),
            (3, 2, "r"),
            (1, 0, "r"),
            (0, 4, "r"),
            (0, 3, "n"),
            (2, 1, "n"),
        ],
        1,
    ),
}


def stationary(P):
    w, v = np.linalg.eig(P.T)
    i = np.argmin(np.abs(w - 1))
    pi = np.real(v[:, i])
    return pi / pi.sum()


def deficit(n, edges, p):
    Pf = R.build(n, edges, p, True)
    Pn = R.build(n, edges, p, False)
    pi = stationary(Pf)
    I = np.eye(n)
    Pi = np.outer(np.ones(n), pi)
    Z = np.linalg.inv(I - Pf + Pi) - Pi
    C_inf = Z[0, 0] - (1 - pi[0])
    # S_inf = sum_{t>=1} N^t(G,G) via the natural chain's fundamental matrix (N has absorbing states)
    S_inf = 0.0
    v = np.zeros(n)
    v[0] = 1.0
    for _ in range(20000):
        v = v @ Pn
        S_inf += v[0]
        if v[0] < 1e-16:
            break
    return S_inf - C_inf, pi[0]


ps = np.logspace(-6, -3, 13)
for name, (n, edges, rho) in GRAPHS.items():
    D = []
    PI = []
    for p in ps:
        d, pi_g = deficit(n, edges, p)
        D.append(d)
        PI.append(pi_g)
    D = np.array(D)
    PI = np.array(PI)
    delta = float(np.polyfit(np.log(ps), np.log(np.abs(D)), 1)[0])
    rho_fit = float(np.polyfit(np.log(ps), np.log(PI), 1)[0])
    print(
        f"{name}: rho(tree)={rho}, pi exponent={rho_fit:.3f}, deficit D(p) exponent delta={delta:.3f}, "
        f"H2 prediction threshold exponent 1/(rho-delta)={1 / (rho - delta) if rho != delta else float('inf'):.3f}"
    )
    print("   D(p) at p=1e-6,1e-4,1e-2:", [float(f"{D[i]:.4g}") for i in (0, 6, 10)])
