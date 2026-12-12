"""Check of the functional R_eff[lam] = (alpha/(1-s)) * int_0^inf exp(-beta0 * int_0^u lam(v) dv) du (02.12.2026).
Family as in wear_timing.py (s=0.5, alpha=0.25, beta0=gamma0=1, s0=0.6, R_c=0.5).
Window limit: lim_{T->inf} F(T, x/T) = -R_c + (alpha/(1-s)) int_0^x exp(-B(u)) du with B(u)=beta0 int_0^u lam.
Exact discrete check: time-dependent chain with lam piecewise constant on windows of rescaled time
  lam(u)=1 on [0,0.5), 2 on [0.5,1.5), 3 on [1.5, inf).
Tests: (a) F_numeric(T, x/T) - phi(x) for x in {1, 3, 6} with T in {2000, 8000}: T*|diff| bounded (O(1/T) scaling)
       (b) R_eff[lam] vs the x->infinity limit of phi.
"""

import numpy as np

from wear_timing import P, s0, Rc, al, s


def lam_t(u_rescaled_time_index, p):
    u = u_rescaled_time_index * p
    if u < 0.5:
        return 1.0
    if u < 1.5:
        return 2.0
    return 3.0


def F_num(T, p):
    v = np.array([1.0, 0.0, 0.0])
    S = 0.0
    ssum = 0.0
    for t in range(1, T + 1):
        lam = lam_t(t, p)
        v = v @ P(p, lam)
        S += v[0]
        ssum += s0**t
    return S - ssum


def phi(x, n=40000):
    u = np.linspace(0.0, x, n)
    lam = np.where(u < 0.5, 1.0, np.where(u < 1.5, 2.0, 3.0))
    # B(u) = int_0^u lam
    du = u[1] - u[0]
    B = np.concatenate([[0.0], np.cumsum(0.5 * (lam[1:] + lam[:-1]) * du)])
    return -Rc + (al / (1 - s)) * np.trapezoid(np.exp(-B), u)


def R_eff_inf(n=200000, umax=60.0):
    u = np.linspace(0.0, umax, n)
    lam = np.where(u < 0.5, 1.0, np.where(u < 1.5, 2.0, 3.0))
    du = u[1] - u[0]
    B = np.concatenate([[0.0], np.cumsum(0.5 * (lam[1:] + lam[:-1]) * du)])
    return (al / (1 - s)) * np.trapezoid(np.exp(-B), u)


print(f"R_eff[lam] (u -> inf) = {R_eff_inf():.6f}; phi(inf) + R_c = {phi(60.0) + Rc:.6f}")
p = 1e-3
for x in (1.0, 3.0, 6.0):
    row = []
    for T in (2000, 8000):
        Tp = int(round(x / p)) if T == 8000 else int(round(x / (2 * p)))
        # use p = x/T directly so that pT = x exactly
        pp = x / T
        Fn = F_num(T, pp)
        row.append((T, Fn - phi(x), T * abs(Fn - phi(x))))
    print(f"x={x}: " + "; ".join(f"T={T}: diff={d:+.2e}, T*|diff|={td:.3f}" for T, d, td in row))
