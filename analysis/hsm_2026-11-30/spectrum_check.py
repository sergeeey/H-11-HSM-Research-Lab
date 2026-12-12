"""Verification of the reserve spectrum and identifiability (02.12.2026).
R(c) := (alpha/(1-s)) * int_0^inf exp(-c B(u)) du,  B(u) = beta0 * int_0^u lam(v) dv.
(1) Piecewise-constant lam with breakpoints 0=u0<...<um, rates l_j:
    R(c) = (alpha/(1-s)) * (1/c) * sum_j (e^{-c B_j} - e^{-c B_{j+1}}) / (beta0 l_j)  (exact exponential sum)
    Check against direct numerical integration for schedules A and C.
(2) Schedules A: l=1 on [0,a), 3 after (a = ln(4/3)); C: l=2 constant. Spectra R_A(c), R_C(c) and their agreement points.
(3) Identifiability of the family: stationary curve gives A1 = alpha*gamma/beta and y = gamma/beta; spectrum with constant
    lam gives x = alpha/beta.  Then beta = A1/(x y), gamma = A1/x, alpha = x beta (bijection). Check by round trip.
"""
import math

import numpy as np

s, al, be0 = 0.5, 0.25, 1.0
a = math.log(4 / 3)


def R_exact_sum(c, lams, us):
    """us = breakpoints [u0=0, u1, ..., um] (last = inf allowed as np.inf), lams = rates per piece."""
    B = [0.0]
    for j, l in enumerate(lams):
        du = us[j + 1] - us[j]
        B.append(B[-1] + be0 * l * du)
    total = 0.0
    for j, l in enumerate(lams):
        if math.isinf(us[j + 1]):
            total += math.exp(-c * B[j]) / (c * be0 * l)
        else:
            total += (math.exp(-c * B[j]) - math.exp(-c * B[j + 1])) / (c * be0 * l)
    return (al / (1 - s)) * total


def R_numeric(c, lam_fun, umax=80.0, n=400001):
    u = np.linspace(0.0, umax, n)
    lam = np.array([lam_fun(x) for x in u])
    du = u[1] - u[0]
    B = np.concatenate([[0.0], np.cumsum(0.5 * (lam[1:] + lam[:-1]) * du)]) * be0
    return (al / (1 - s)) * np.trapezoid(np.exp(-c * B), u)


def lam_A(u):
    return 1.0 if u < a else 3.0


print('(1) exact exponential sum vs numerical integral:')
for c in (0.5, 1.0, 2.0):
    ex = R_exact_sum(c, [1.0, 3.0], [0.0, a, np.inf])
    nu = R_numeric(c, lam_A)
    print(f'   A, c={c}: exact={ex:.8f}, numeric={nu:.8f}, diff={ex - nu:+.1e}')
    exC = R_exact_sum(c, [2.0], [0.0, np.inf])
    print(f'   C, c={c}: exact={exC:.8f}; closed form 0.25/c = {0.25 / c:.8f}')

print('(2) spectra on a grid; agreement points (R_A(c) = R_C(c)):')
cs = np.linspace(0.2, 5.0, 4801)
diff = np.array([R_exact_sum(c, [1.0, 3.0], [0.0, a, np.inf]) - R_exact_sum(c, [2.0], [0.0, np.inf]) for c in cs])
sign_changes = [round(cs[i], 4) for i in range(len(cs) - 1) if diff[i] == 0 or diff[i] * diff[i + 1] < 0]
print(f'   sign changes of R_A - R_C at c = {sign_changes}; R_A(1)-R_C(1) = {diff[np.argmin(np.abs(cs - 1.0))]:+.2e}')

print('(3) identifiability round trip:')
for (A_, B_, G_) in [(0.25, 1.0, 1.0), (0.5, 2.0, 0.7), (0.1, 0.4, 3.0)]:
    alpha, beta, gamma = A_, B_, G_
    A1 = alpha * gamma / beta
    yv = gamma / beta
    xv = alpha / beta
    beta_r = A1 / (xv * yv)
    gamma_r = A1 / xv
    alpha_r = xv * beta_r
    print(f'   true (alpha,beta,gamma)=({alpha},{beta},{gamma}) -> recovered ({alpha_r:.6f},{beta_r:.6f},{gamma_r:.6f})')
