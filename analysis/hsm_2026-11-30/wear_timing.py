"""Time-dependent wear inside the transient window (02.12.2026).

Family (s=0.5, alpha=0.25, gamma0=1, beta0=1, s0=0.6): G stays s; G->D1 (1-s); D1->G alpha p;
D1->D2 beta(t) p; D2->D1 gamma(t) p^2; beta(t)=beta0*lam(t), gamma(t)=gamma0*lam(t).
Wear: a single diagnosis at step t_d = sigma_d / p sets lam = LAM (before: lam=1). Constant-lam case = quasi-static.
Exact numerical F(T) = sum_{t<=T} P^{(t)}(G,G) - sum s0^t (time-dependent product of matrices).
Window-law prediction (x = pT): F -> -R_c + (alpha/(1-s)) * int_0^x exp(-B(sigma)) dsigma,
  B(sigma) = beta0 * [sigma + (LAM-1)*max(sigma - sigma_d, 0)]   (rescaled time sigma = p t).
Checks:
 (i) sigma_d = 0 reproduces R_0/LAM for the reserve (k_c formula, quasi-static);
 (ii) sigma_d > 0 gives a larger effective reserve than R_0/LAM: the reduction is weighted by exp(-beta0 sigma_d).
"""

import math

import numpy as np

s, al, ga0, be0, s0 = 0.5, 0.25, 1.0, 1.0, 0.6
Rc = s0 / (1 - s0) - s / (1 - s)
R0 = al / ((1 - s) * be0)


def P(p, lam):
    bb, gg = be0 * lam, ga0 * lam
    return np.array(
        [[s, 1 - s, 0.0], [al * p, 1 - (al + bb) * p, bb * p], [0.0, gg * p * p, 1 - gg * p * p]]
    )


def F_num(T, p, LAM, sigma_d):
    """sigma_d = None: no diagnosis (lam = 1 all the time)."""
    v = np.array([1.0, 0.0, 0.0])
    S = 0.0
    sum_s0 = 0.0
    td = None if sigma_d is None else sigma_d / p
    for t in range(1, T + 1):
        lam = 1.0 if (td is None or t <= td) else LAM
        v = v @ P(p, lam)
        S += v[0]
        sum_s0 += s0**t
    return S - sum_s0


def phi_pred(x, LAM, sigma_d, n=20000):
    """-R_c + (alpha/(1-s)) * int_0^x exp(-B(sigma)) dsigma."""
    sig = np.linspace(0.0, x, n)
    if sigma_d is None:
        B = be0 * sig
    else:
        B = be0 * (sig + (LAM - 1) * np.maximum(sig - sigma_d, 0.0))
    integrand = np.exp(-B)
    return -Rc + (al / (1 - s)) * np.trapezoid(integrand, sig)


def R_eff(LAM, sigma_d):
    """Effective reserve as x -> infinity."""
    if sigma_d is None:
        return R0
    return R0 * (1 - (1 - 1 / LAM) * math.exp(-be0 * sigma_d))


if __name__ == "__main__":
    print(f"R0={R0}, R_c={Rc}, R0/2={R0 / 2}")
    print("(i) quasi-static (wear at sigma_d=0): R_eff vs R0/LAM")
    for LAM in (1.5, 2.0, 3.0):
        print(f"   LAM={LAM}: R_eff={R_eff(LAM, 0.0):.6f}, R0/LAM={R0 / LAM:.6f}")
    print("(ii) numeric check: x=pT=5, p=1e-3, T=5000, LAM=2")
    p = 1e-3
    T = 5000
    x = p * T
    for sd in (None, 0.0, 0.5, 2.0):
        num = F_num(T, p, 2.0, sd)
        pred = phi_pred(x, 2.0, sd)
        r = R_eff(2.0, sd) if sd is not None else R0
        print(
            f"   sigma_d={sd}: numeric F={num:.6f}, window prediction={pred:.6f}, R_eff(inf)={r:.6f}, "
            f"diff={num - pred:+.2e}"
        )
    print("k_c formula (quasi-static, R_k=R0/(1+eta k)):")
    for eta in (0.1, 0.2):
        kc = (R0 / Rc - 1) / eta
        print(
            f"   eta={eta}: k_c=(R0/R_c-1)/eta={kc:.3f} (here R0=R_c, so k_c=0: any wear crosses critical)"
        )
