"""Fit of the window-effective critical law for the rho=3 chain and exact Bernoulli detection constants (02.12.2026).
Data: nu*p*T at T = 1e3, 1e4, 1e5, 1e6 from rho3_critical.py (reliable range).
Candidates: asymptotic-rho law (rho-1) lnT - rho lnlnT (rho=3 -> 2 lnT - 3 lnlnT) vs window law lnT - 2 lnlnT (rho_eff=2).
Bernoulli: detection constant for a 2x rescaling of the deep rate, N_min * p = (4(1-s)/alpha) * min_v 1/(v(1-v)^2).
"""

import math

import numpy as np
from scipy.optimize import minimize_scalar

T = np.array([1e3, 1e4, 1e5, 1e6])
z = np.array([4.4943, 6.0283, 7.7590, 9.7865])
lt, llt = np.log(T), np.log(np.log(T))

print("rho=3 asymptotic law (2 lnT - 3 lnlnT) residual:", np.round(z - (2 * lt - 3 * llt), 3))
print("window law rho_eff=2 (lnT - 2 lnlnT) residual:  ", np.round(z - (lt - 2 * llt), 3))
A = np.c_[lt, -llt, np.ones(4)]
sol = np.linalg.lstsq(A, z, rcond=None)[0]
print("free fit z = a lnT - b lnlnT + c: a, b, c =", np.round(sol, 3))

r = minimize_scalar(lambda v: -(v * (1 - v) ** 2), bounds=(1e-6, 1 - 1e-6), method="bounded")
v = r.x
fmin = 1.0 / (-r.fun)
print(
    f"argmin v = {v:.6f} (1/3 = {1 / 3:.6f}); u* = -ln v = {-math.log(v):.6f} (ln 3 = {math.log(3):.6f}); min f = {fmin:.6f} (27/4 = 6.75)"
)
s, al = 0.5, 0.25
print(
    f"N_min * p = 4(1-s)/alpha * min f = {4 * (1 - s) / al * fmin:.4f} (exact 27(1-s)/alpha = {27 * (1 - s) / al})"
)
