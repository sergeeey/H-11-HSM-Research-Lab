"""Exact decomposition of the accumulated functional reward and which term sets the threshold (02.12.2026).

Reward r = indicator of G. Diagnosing chain P = P_full(p), natural chain N = P_nat.
F(T,p) = sum_{t=1..T} [P^t(G,G) - N^t(G,G)].
Stationary part: T*pi(p) with pi = stationary G-probability of P (pi_nat(G) = 0 for natural chain).
Transient part: C(T,p) = sum_{t=1..T} [P^t(G,G) - pi(p)].
Exact identity checked: F = T*pi(p) + C(T,p) - S_nat(T), S_nat(T) = sum_{t=1..T} N^t(G,G).
Question: at the threshold p*(T), which of T*pi and C carries the balance?
Graphs (L0: descriptive): chain2, chain3 (rho 2, 3, damage chain with natural degradation),
two_trap (rho 1, gamma 1), trap220 (rho 1, threshold exponent 2; no damage edge from G).
"""

import numpy as np

import traps_random as R

GRAPHS = {
    "chain2": (3, [(0, 1, "n"), (0, 1, "d"), (1, 2, "n"), (2, 1, "r"), (1, 0, "r")]),
    "chain3": (
        4,
        [(0, 1, "n"), (0, 1, "d"), (1, 2, "n"), (2, 3, "n"), (3, 2, "r"), (2, 1, "r"), (1, 0, "r")],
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
    ),
}
TS = [400, 1600, 6400]


def stationary_G(P):
    w, v = np.linalg.eig(P.T)
    i = np.argmin(np.abs(w - 1))
    pi = np.real(v[:, i])
    return float(pi[0] / pi.sum())


def sums(P, T):
    """Return sum_{t=1..T} P^t(G,G) and the same for the natural chain handled by caller."""
    v = np.zeros(P.shape[0])
    v[0] = 1.0
    s = 0.0
    for _ in range(T):
        v = v @ P
        s += v[0]
    return s


if __name__ == "__main__":
    for name, (n, edges) in GRAPHS.items():
        # identity check at one p
        p_test = 0.01
        Pf = R.build(n, edges, p_test, True)
        Pn = R.build(n, edges, p_test, False)
        pi = stationary_G(Pf)
        T0 = 300
        lhs = sums(Pf, T0) - sums(Pn, T0)
        rhs = T0 * pi + (sums(Pf, T0) - T0 * pi) - sums(Pn, T0)
        print(f"{name}: identity check at p=0.01, T={T0}: |lhs-rhs| = {abs(lhs - rhs):.2e}")
        rows = []
        for T in TS:
            p = R.threshold(n, edges, T)
            if p is None:
                rows.append((T, None))
                continue
            Pf = R.build(n, edges, p, True)
            Pn = R.build(n, edges, p, False)
            pi = stationary_G(Pf)
            Cf = sums(Pf, T) - T * pi  # transient part (full chain)
            Sn = sums(Pn, T)  # natural chain (no diagnosis)
            rows.append(
                (
                    T,
                    round(p, 6),
                    round(T * pi, 4),
                    round(Cf, 4),
                    round(Sn, 4),
                    round(T * pi / max(abs(Cf), 1e-12), 4),
                )
            )
        print("   T, p*, T*pi, C_full, S_nat, (T*pi)/|C|:")
        for r in rows:
            print("  ", r)
