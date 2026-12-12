"""Follow-up checks (03.12.2026).

(E1) Critical linear repair WITH immigration b: is ln E ~ kappa * ln n with kappa = 1/(-ln q)?
     Tested at (p=0.05, b=1) [known from scaling_D: kappa_meas ~ 19.5] and at (p=0.10, b=1), (p=0.05, b=2).
(E2) Budget dominance (protocol P-BUD): any organization with at most B repairs per step (random, here
     uniform on {0..B}) should have E <= E of the central chain with repair exactly min(damaged, B).
(E3) Sublinear repair k=sqrt(X), b=1, rho=0.5: continue to n=192 to see whether ln E levels off.

Run: `python scaling_E_checks.py`
"""

import math

import mpmath as mp

from scaling_C_regimes import build_P

mp.mp.dps = 70


def lifetime_from_P(P, n):
    A = mp.matrix(n, n)
    for X in range(1, n + 1):
        i = X - 1
        A[i, i] = 1
        for Y in range(1, n + 1):
            A[i, Y - 1] -= P[X][Y]
    h = mp.lu_solve(A, mp.matrix([1] * n))
    return h[n - 1]


def build_budget_P(n, B, p, mode):
    """mode='central': repaired = min(n-X, B); mode='uniform': repaired = min(n-X, U), U ~ Unif{0..B}."""
    q = 1 - p
    Bq = [[mp.binomial(M, Y) * q**Y * p ** (M - Y) for Y in range(M + 1)] for M in range(n + 1)]
    P = [[mp.mpf(0)] * (n + 1) for _ in range(n + 1)]
    P[0][0] = mp.mpf(1)
    for X in range(1, n + 1):
        if mode == "central":
            outcomes = [(1, B)]
        else:
            outcomes = [(mp.mpf(1) / (B + 1), u) for u in range(B + 1)]
        for pr, u in outcomes:
            rep = min(n - X, u)
            M = X + rep
            for Y in range(M + 1):
                P[X][Y] += pr * Bq[M][Y]
    return P


def check_E1():
    print("== E1: critical linear repair with immigration: local exponent d lnE / d ln n ==")
    for pv, b in (("0.05", 1), ("0.10", 1), ("0.05", 2)):
        p = mp.mpf(pv)
        q = 1 - p
        rho_c = p / q
        kappa = 1 / (-mp.log(q))
        ns = [32, 48, 64, 80]
        vals = []
        for n in ns:
            from scaling_C_regimes import build_P as bP

            P = bP(n, b, rho_c, "lin", p)
            vals.append(lifetime_from_P(P, n))
        print(f"  p={pv}, b={b}: predicted kappa=1/(-ln q)={mp.nstr(kappa, 6)}")
        for i in range(len(ns) - 1):
            ex = (mp.log(vals[i + 1]) - mp.log(vals[i])) / (mp.log(ns[i + 1]) - mp.log(ns[i]))
            print(
                f"    n {ns[i]}->{ns[i + 1]}: E={mp.nstr(vals[i + 1], 6)}  local kappa={mp.nstr(ex, 6)}",
                flush=True,
            )


def check_E2():
    print("\n== E2: budget dominance: uniform random repairs <= B vs central B ==")
    p = mp.mpf("0.05")
    for B in (1, 2):
        for n in (12, 16, 20):
            Pc = build_budget_P(n, B, p, "central")
            Pu = build_budget_P(n, B, p, "uniform")
            ec = lifetime_from_P(Pc, n)
            eu = lifetime_from_P(Pu, n)
            print(
                f"  B={B} n={n}: E_central={mp.nstr(ec, 8)}  E_uniform={mp.nstr(eu, 8)}  "
                f"dominated (E_uniform <= E_central): {eu <= ec}",
                flush=True,
            )


def check_E3():
    print("\n== E3: sublinear k=sqrt(X), b=1, rho=0.5 at larger n ==")
    p = mp.mpf("0.05")
    prev = None
    for n in (144, 192):
        P = build_P(n, 1, mp.mpf("0.5"), "sqrt", p)
        e = lifetime_from_P(P, n)
        le = mp.log(e)
        msg = f"  n={n}: E={mp.nstr(e, 8)} lnE={mp.nstr(le, 8)}"
        if prev is not None:
            msg += f"  dlnE/dn={mp.nstr((le - prev) / (n - prev_n), 6)}"
        print(msg, flush=True)
        prev, prev_n = le, n


if __name__ == "__main__":
    check_E1()
    check_E2()
    check_E3()
