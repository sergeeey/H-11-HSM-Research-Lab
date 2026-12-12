"""Equal stationary asymptotics, different transient reserve (02.12.2026).
Family of family_limit.py: pi_G(p) ~ c*p^2 with c = alpha*gamma/((1-s)*beta) (derived from detailed balance).
Transient reserve (asymptotic excess G-time from the pool): R = (alpha/beta)/(1-s).
Pair A: s=0.5, alpha=1, beta=1, gamma=1   -> c=2, R=2, threshold x* = ln(4/3) (for s0=0.6)
Pair B: s=0.5, alpha=2, beta=1, gamma=0.5 -> c=2, R=4, threshold x* = -ln(7/8)
Checks: (i) pi_G(p)/p^2 at small p for both; (ii) exact root p*(T)*T at T=10^4 vs x*; (iii) violator 1 of
traps_targeted at T = 4000, 16000, 64000 (asymptotic break vs finite-horizon effect).
"""

import json
import math

import numpy as np

import traps_random as R
from family_limit import F, phi


def chain(s, al, be, ga, p):
    return np.array(
        [
            [s, 1 - s, 0.0],
            [al * p, 1 - (al + be) * p, be * p],
            [0.0, ga * p * p, 1 - ga * p * p],
        ]
    )


def piG(s, al, be, ga, p):
    P = chain(s, al, be, ga, p)
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    return pi[0] / pi.sum()


def root_x(s, al, be, ga, s0, T):
    lo, hi = 1e-9, 5.0
    f = lambda x: F(T, x, s, al, be, ga, s0)
    flo = f(lo)
    if (f(hi) > 0) == (flo > 0):
        return None
    for _ in range(50):
        mid = (lo + hi) / 2
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2


pairs = {"A": (0.5, 1.0, 1.0, 1.0), "B": (0.5, 2.0, 1.0, 0.5)}
s0 = 0.6
for name, (s, al, be, ga) in pairs.items():
    c = al * ga / ((1 - s) * be)
    R_tr = (al / be) / (1 - s)
    xstar_pred = -math.log(1 - (1 - s0 / (1 - s0) * (1 - s))) if False else None
    # solve phi(x)=0 exactly: (s + (al/be)(1-e^{-be x}))/(1-s) = s0/(1-s0)
    target = s0 / (1 - s0) * (1 - s) - s
    frac = target * be / al
    xs = -math.log(1 - frac) / be if frac < 1 else None
    pis = [piG(s, al, be, ga, p) / p**2 for p in (1e-4, 1e-5)]
    print(
        f"pair {name}: pi_G/p^2 -> {pis[-1]:.6f} (predicted c={c:.6f}); transient reserve R={R_tr:.4f}; "
        f"predicted x*={xs:.6f}"
    )
    T = 10000
    x_num = root_x(s, al, be, ga, s0, T)
    print(f"   numeric root x_T = p*(T)*T at T={T}: {x_num:.6f}  (phi root {xs:.6f})")

# violator 1 (traps_targeted): does p*T converge?
rows = json.load(open("traps_targeted_rows_101.json", encoding="utf-8"))
v1 = [r for r in rows if r["loc"] > 0.75][1]
n = v1["n"]
edges = [(int(i), int(j), t) for (i, j, t) in v1["edges"]]
out = []
for T in (4000, 16000, 64000):
    p = R.threshold(n, edges, T)
    out.append((T, None if p is None else round(p * T, 5)))
print("violator 1 (n=%d, local=%.3f): p*T at T=4000,16000,64000:" % (n, v1["loc"]), out)
