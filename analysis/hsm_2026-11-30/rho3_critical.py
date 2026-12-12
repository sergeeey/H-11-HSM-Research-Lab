"""Audit of the generalised critical law on a rho=3 birth-death chain (02.12.2026).
States 0=G, 1=D1, 2=D2, 3=D3. Detailed-balance (birth-death) rates:
  0->1: (1-s)          1->0: alpha p        1->2: beta p        2->1: gamma p^2
  2->3: delta p^2      3->2: eps p^3        (self-loops fill the rows)
Stationary: pi_1/pi_0 = (1-s)/(alpha p), pi_2/pi_1 = beta/(gamma p), pi_3/pi_2 = delta/(eps p)  =>  pi_G ~ c p^3, rho=3.
Spectral exact F(T,p) = T pi + sum_k w_k lam_k(1-lam_k^T)/(1-lam_k) - sum_t s0^t, w_k = R[0,k] L[k,0].
Quantities: slow eigenvalue lam_s = 1 - nu p + ..., R = lim A_s/(1-lam_s) (transient reserve), c = lim pi_G/p^3.
Tune alpha so that R = R_c = s0/(1-s0) - s/(1-s). Then at R=R_c:
   Res(T,p) := F - T pi + R exp(-nu p T) ~ kappa' p   (linear correction; sign decides the critical regime)
Prediction if kappa' > 0 (log regime): nu p* T = ln T - lnln T + O(1)  (stationary term subdominant for rho>2)
Prediction if kappa' < 0 (polynomial regime): p*(T) ~ (|kappa'|/(c T))^(1/(rho-1)) = (|kappa'|/(cT))^(1/2)
Literal generalisation (rho-1) ln T - rho lnln T is valid only if rho <= 2 (stationary term dominates kappa p).
"""

import math

import numpy as np

s, s0 = 0.5, 0.6
beta, gamma, delta, eps = 1.0, 1.0, 1.0, 1.0
Rc = s0 / (1 - s0) - s / (1 - s)


def P(p, alpha):
    f0 = 1 - s
    b1 = alpha * p
    f1 = beta * p
    b2 = gamma * p * p
    f2 = delta * p * p
    b3 = eps * p**3
    M = np.zeros((4, 4))
    M[0, 0] = s
    M[0, 1] = f0
    M[1, 0] = b1
    M[1, 2] = f1
    M[2, 1] = b2
    M[2, 3] = f2
    M[3, 2] = b3
    for i in range(4):
        M[i, i] = 1 - M[i].sum() + M[i, i]
    return M


def spec(p, alpha):
    M = P(p, alpha)
    lam, Rm = np.linalg.eig(M)
    Lm = np.linalg.inv(Rm)
    return lam, Rm, Lm


def pi_G(p, alpha):
    # stationary law of the row-stochastic P is the LEFT eigenvector for eigenvalue 1: pi = Lm[k,:]
    lam, Rm, Lm = spec(p, alpha)
    k = np.argmin(np.abs(lam - 1))
    row = np.real(Lm[k, :])
    return row[0] / row.sum()


def slow_data(p, alpha):
    lam, Rm, Lm = spec(p, alpha)
    idx = [k for k in range(4) if abs(lam[k] - 1) > 1e-9]
    k = max(idx, key=lambda j: np.real(lam[j]))  # slow = largest eigenvalue below 1
    A = np.real(Rm[0, k] * Lm[k, 0])
    return np.real(lam[k]), A


def F(T, p, alpha):
    lam, Rm, Lm = spec(p, alpha)
    tot = 0.0
    for k in range(4):
        w = Rm[0, k] * Lm[k, 0]
        if abs(lam[k] - 1) < 1e-9:
            tot += w * T
        else:
            tot += w * lam[k] * (1 - lam[k] ** T) / (1 - lam[k])
    return float(np.real(tot)) - s0 * (1 - s0**T) / (1 - s0)


# (1) R as function of alpha (linear?), tune alpha to R = R_c
p0 = 1e-5
for alpha in (1.0, 2.0):
    lam_s, A = slow_data(p0, alpha)
    R_num = A / (1 - lam_s)
    print(
        f"alpha={alpha}: lam_s={lam_s:.9f}, (1-lam_s)/p={(1 - lam_s) / p0:.6f}, R_num={R_num:.6f}"
    )
lam_s1, A1 = slow_data(p0, 1.0)
R1 = A1 / (1 - lam_s1)
alpha_star = Rc / R1
lam_s, A = slow_data(p0, alpha_star)
nu = (1 - lam_s) / p0
R = A / (1 - lam_s)
c = pi_G(1e-4, alpha_star) / 1e-12
print(f"alpha*={alpha_star:.6f}; R={R:.6f} (R_c={Rc}); nu={nu:.6f}; c = pi_G/p^3 = {c:.6f}")

# (2) residual Res = F - T pi + R exp(-nu p T) at T large, p = y/T
for T in (10**6, 10**7):
    for y in (5.0, 10.0):
        p = y / T
        res = F(T, p, alpha_star) - T * pi_G(p, alpha_star) + R * math.exp(-nu * p * T)
        print(f"(2) T={T:.0e}, y={y}: Res={res:.6e}, kappa'(est)=Res*T/y={res * T / y:.4f}")


# (3) root p*(T)
def root(T):
    lo, hi = 1e-9, 0.5
    flo = F(T, lo, alpha_star)
    if (F(T, hi, alpha_star) > 0) == (flo > 0):
        return None
    for _ in range(70):
        m = (lo + hi) / 2
        fm = F(T, m, alpha_star)
        if (fm > 0) == (flo > 0):
            lo, flo = m, fm
        else:
            hi = m
    return (lo + hi) / 2


Ts = [10**3, 10**4, 10**5, 10**6, 10**7, 10**8]
pr = []
for T in Ts:
    p = root(T)
    pr.append(p)
    print(
        f"(3) T={T:.0e}: p*={p if p is None else f'{p:.6e}'}; nu p* T={None if p is None else round(nu * p * T, 4)}"
    )
ok = [(T, p) for T, p in zip(Ts, pr) if p is not None]
if len(ok) >= 3:
    x = np.log([t for t, _ in ok])
    y = np.log([p for _, p in ok])
    print(f"(3) local slopes d log p*/d log T: {np.round(np.diff(y) / np.diff(x), 4).tolist()}")
