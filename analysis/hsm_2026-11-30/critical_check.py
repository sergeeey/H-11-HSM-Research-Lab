"""Critical law at R = R_c for the family (02.12.2026).
Family: s, alpha, beta, gamma (D2->D1 rate coefficient, not the old relaxation exponent), p.
Exact spectral evaluation: P^t(G,G) = sum_k R[G,k] lam_k^t L[k,G] (diagonalisable), so
  F(T,p) = T*pi_G + sum_{k: lam_k != 1} R L * lam_k (1 - lam_k^T)/(1 - lam_k) - sum_{t=1..T} s0^t.
Checks:
 (E1) eigen-expansions: lam_slow = 1 - beta p + O(p^2), lam_fast = s - alpha p + O(p^2), A_slow = alpha p/(1-s) + O(p^2)
 (E2) critical candidate F ~ c T p^2 - R exp(-beta p T) at R = R_c
 (E3) root p*(T): compare with the log bracket [ln T - 2 ln ln T + ln(R beta^2/c)]/(beta T) and the Lambert form
      2 W((beta/2) sqrt(R T / c)) / (beta T); report differences and their decay in T.
Parameters: s=0.5, alpha=0.25, beta=1, gamma_D=1, s0=0.6  =>  R = 0.5 = R_c, c = gamma_D*R = 0.5.
"""

import math

import numpy as np
from scipy.special import lambertw

s, al, be, ga, s0 = 0.5, 0.25, 1.0, 1.0, 0.6
Rr = al / ((1 - s) * be)
Rc = s0 / (1 - s0) - s / (1 - s)
c = ga * Rr
print(f"R={Rr}, R_c={Rc}, c={c}")


def P(p):
    return np.array(
        [[s, 1 - s, 0.0], [al * p, 1 - (al + be) * p, be * p], [0.0, ga * p * p, 1 - ga * p * p]]
    )


def spectral(p):
    M = P(p)
    lam, Rm = np.linalg.eig(M)
    Lm = np.linalg.inv(Rm)
    return lam, Rm, Lm


def F_exact(T, p):
    lam, Rm, Lm = spectral(p)
    tot = 0.0
    for k in range(3):
        w = Rm[0, k] * Lm[k, 0]
        if abs(lam[k] - 1) < 1e-12:
            tot += w * T  # stationary part T*pi_G
        else:
            lk = lam[k]
            tot += w * lk * (1 - lk**T) / (1 - lk)
    s0sum = s0 * (1 - s0**T) / (1 - s0)
    return float(np.real(tot)) - s0sum


# (E1) eigen-expansions
for p in (1e-3, 1e-4):
    lam, Rm, Lm = spectral(p)
    idx_slow = np.argmin(np.abs(lam - (1 - be * p)))
    idx_fast = np.argmin(np.abs(lam - (s - al * p)))
    Aslow = Rm[0, idx_slow] * Lm[idx_slow, 0]
    print(
        f"(E1) p={p}: lam_slow-(1-beta p)={np.real(lam[idx_slow]) - (1 - be * p):.3e} (O(p^2)={p * p:.1e}); "
        f"lam_fast-(s-alpha p)={np.real(lam[idx_fast]) - (s - al * p):.3e}; "
        f"A_slow/(alpha p/(1-s))={np.real(Aslow) / (al * p / (1 - s)):.6f}"
    )

# (E2) candidate vs exact at p = y/T
for T in (10**3, 10**4, 10**5):
    for y in (2.0, 5.0):
        p = y / T
        cand = c * T * p * p - Rr * math.exp(-be * p * T)
        ex = F_exact(T, p)
        print(
            f"(E2) T={T}, y={y}: exact F={ex:.6e}, candidate={cand:.6e}, diff={ex - cand:.3e} (relative to R e^(-beta y)={Rr * math.exp(-be * y):.3e})"
        )


# (E3) root p*(T)
def root(T):
    lo, hi = 1e-9, 0.5
    flo = F_exact(T, lo)
    if (F_exact(T, hi) > 0) == (flo > 0):
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        fm = F_exact(T, mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2


print("(E3) root p*(T)*beta*T vs bracket and Lambert:")
for T in (10**3, 10**4, 10**5, 10**6, 10**7):
    p = root(T)
    if p is None:
        print(T, "no root")
        continue
    bracket = (math.log(T) - 2 * math.log(math.log(T)) + math.log(Rr * be * be / c)) / (be * T)
    W = 2 * float(np.real(lambertw((be / 2) * math.sqrt(Rr * T / c)))) / (be * T)
    z = be * p * T
    print(
        f"  T={T:.0e}: p*={p:.8e}; beta*p*T={z:.6f}; bracket beta*T*p_br={be * T * bracket:.6f}; "
        f"Lambert beta*T*p_W={be * T * W:.6f}; diff bracket={z - be * T * bracket:+.4f}; diff Lambert={z - be * T * W:+.4f}"
    )
