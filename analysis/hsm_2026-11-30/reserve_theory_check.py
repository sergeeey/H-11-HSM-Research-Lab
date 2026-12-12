"""Checks for the transient-reserve theory of the family (02.12.2026).
Family: G stays s, G->D1 1-s; D1->G alpha*p, D1->D2 beta*p, D1 stays 1-(alpha+beta)p; D2->D1 gamma*p^2.
Baseline: natural chain with G stay s0, sum s0^t.
Definitions: R = alpha/((1-s)beta) (transient reserve), c = alpha*gamma/((1-s)beta) (stationary coefficient),
R_c = s0/(1-s0) - s/(1-s) (critical reserve), phi(x) = (s/(1-s) - s0/(1-s0)) + R(1-exp(-beta x)).
Tests:
 (A) exact stationary law pi_G(p) = alpha*gamma p^2 / ((1-s)beta + (1-s)gamma p + alpha gamma p^2) (detailed balance)
 (B) supercritical R > R_c: root x* = -(1/beta) ln(1 - R_c/R) (numerical root at T = 10^4)
 (C) subcritical R < R_c: p*(T)*sqrt(T) -> sqrt((R_c - R)/c) with c = gamma*R (numerical roots at several T)
 (D) time-rescaling of the deep block: (beta, gamma) -> (lam beta, lam gamma): pi_G(p) exactly unchanged; thresholds change.
"""

import math

import numpy as np

from family_limit import F


def pi_exact(s, al, be, ga, p):
    num = al * ga * p * p
    den = (1 - s) * be + (1 - s) * ga * p + al * ga * p * p
    return num / den


def pi_numeric(s, al, be, ga, p):
    P = np.array(
        [[s, 1 - s, 0.0], [al * p, 1 - (al + be) * p, be * p], [0.0, ga * p * p, 1 - ga * p * p]]
    )
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    return pi[0] / pi.sum()


def root_p(T, s, al, be, ga, s0, lo=1e-9, hi=0.5):
    f = lambda p: F(T, p * T, s, al, be, ga, s0)
    flo = f(lo)
    if (f(hi) > 0) == (flo > 0):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2


s0 = 0.6
Rc = s0 / (1 - s0) - 0.5 / 0.5  # s=0.5 => s/(1-s)=1
print(f"R_c = {Rc:.4f}")

# (A) exact stationary law
for s, al, be, ga in [(0.5, 1, 1, 1), (0.5, 2, 1, 0.5), (0.5, 1, 2, 2)]:
    for p in (0.1, 0.01):
        print(
            f"(A) s={s},al={al},be={be},ga={ga},p={p}: exact {pi_exact(s, al, be, ga, p):.12g} numeric {pi_numeric(s, al, be, ga, p):.12g}"
        )

# (B) supercritical: R = 2 (pair A) and R = 1 (time-rescaled B)
for s, al, be, ga in [(0.5, 1, 1, 1), (0.5, 1, 2, 2)]:
    R = al / ((1 - s) * be)
    xs = -(1 / be) * math.log(1 - Rc / R)
    T = 10000
    p = root_p(T, s, al, be, ga, s0)
    print(f"(B) R={R:.3f} (be={be}): predicted x*={xs:.6f}, numeric p*T={p * T:.6f} at T={T}")

# (C) subcritical: R < R_c. choose s=0.5, alpha=0.1, beta=1: R = 0.2
for ga in (1.0, 2.0):
    s, al, be = 0.5, 0.1, 1.0
    R = al / ((1 - s) * be)
    c = al * ga / ((1 - s) * be)
    pred = math.sqrt((Rc - R) / c)
    row = []
    for T in (2500, 10000, 40000):
        p = root_p(T, s, al, be, ga, s0, lo=1e-9, hi=2.0 / math.sqrt(T) * 4)
        row.append((T, None if p is None else round(p * math.sqrt(T), 5)))
    print(f"(C) gamma={ga}: R={R}, c={c}, predicted p*sqrt(T)={pred:.5f}; numeric {row}")

# (D) time-rescaling invariance of stationary law; thresholds differ
for lam in (1.0, 2.0, 0.5):
    s, al, be, ga = 0.5, 1.0, lam * 1.0, lam * 1.0
    print(
        f"(D) lambda={lam}: pi_G(0.01)={pi_exact(s, al, be, ga, 0.01):.12g}; R={al / ((1 - s) * be):.4f}"
    )
    T = 10000
    p = root_p(T, s, al, be, ga, s0)
    print(f"     numeric p*T={p * T:.6f}")
