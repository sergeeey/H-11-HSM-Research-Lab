"""Critical wear count with timing, and detection-induced crossing (02.12.2026).
Example with R0 > R_c: alpha=0.5 (R0 = alpha/((1-s) beta0) = 1), s=0.5, s0=0.6 (R_c = 0.5), beta0=1.
Each wear unit multiplies lam by (1+eta): beta(k) = beta0 (1+eta k). Effective reserve after m diagnoses at window-times
sigma_1<...<sigma_m: R_eff = (alpha/(1-s)) int_0^inf exp(-B(sigma)) dsigma, B(sigma) = beta0 int_0^sigma Lam(s) ds,
Lam(s) = 1 + eta * #{j : sigma_j <= s}. Critical count m_c = min{m : R_eff < R_c}.
(a) quasi-static (all sigma_j = 0): R_eff = R0/(1+eta m), m_c = (R0/R_c - 1)/eta = 1/eta.
(b) spaced schedules (sigma_j = j*Delta): m_c grows (monotone): diagnoses late in the window cost less reserve.
(c) detection crossing: one event-based probe changes beta by beta0*eta; detection of a one-unit wear change needs
    N_det = 4 Q(1-Q)/(dQ/dbeta * eta)^2 probes (Q from the first-return limit). Ratio N_det/m_c -> infinity as eta -> 0.
"""

import math

import numpy as np

al, s, s0, beta0 = 0.5, 0.5, 0.6, 1.0
R0 = al / ((1 - s) * beta0)
Rc = s0 / (1 - s0) - s / (1 - s)


def R_eff(eta, sigmas, n=40000, smax=60.0):
    sig = np.linspace(0.0, smax, n)
    Lam = np.ones_like(sig)
    for sj in sigmas:
        Lam += eta * (sig >= sj)
    # B(sigma) = beta0 * int_0^sigma Lam
    dsig = sig[1] - sig[0]
    B = beta0 * np.concatenate([[0.0], np.cumsum(0.5 * (Lam[1:] + Lam[:-1]) * dsig)])
    return (al / (1 - s)) * np.trapezoid(np.exp(-B), sig)


def m_crit(eta, spacing):
    m = 0
    while True:
        m += 1
        sigmas = [j * spacing for j in range(m)]
        if R_eff(eta, sigmas) < Rc:
            return m
        if m > 500:
            return None


print(f"R0={R0}, R_c={Rc}, quasi-static k_c=(R0/R_c-1)/eta")
for eta in (0.1, 0.05):
    qs = m_crit(eta, 0.0)
    print(f"(a) eta={eta}: quasi-static m_c={qs} (formula 1/eta={1 / eta:.0f})")
    for sp in (0.5, 1.0, 2.0):
        mc = m_crit(eta, sp)
        print(f"(b) eta={eta}, spacing={sp} (window units): m_c={mc}")


def Q(beta, u=1.0, alpha=al):
    return alpha / (alpha + beta) * (1 - math.exp(-(alpha + beta) * u))


dQdb = (Q(beta0 + 1e-6) - Q(beta0 - 1e-6)) / 2e-6
Qv = Q(beta0)
print(f"(c) dQ/dbeta at beta0=1, u=1: {dQdb:.5f}; Q={Qv:.5f}")
for eta in (0.1, 0.05, 0.02):
    Ndet = 4 * Qv * (1 - Qv) / (abs(dQdb) * eta) ** 2
    mc = 1 / eta
    print(f"   eta={eta}: N_det={Ndet:.1f} probes, m_c={mc:.0f}, N_det/m_c={Ndet / mc:.1f}")
