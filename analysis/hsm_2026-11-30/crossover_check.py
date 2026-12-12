import math
import numpy as np
s, be, ga, s0 = 0.5, 1.0, 1.0, 0.6
Rc = s0/(1-s0) - s/(1-s)
def F_exact(T, p, al):
    M = np.array([[s, 1-s, 0.0], [al*p, 1-(al+be)*p, be*p], [0.0, ga*p*p, 1-ga*p*p]])
    lam, Rm = np.linalg.eig(M); Lm = np.linalg.inv(Rm)
    tot = 0.0
    for k in range(3):
        w = Rm[0,k]*Lm[k,0]
        if abs(lam[k]-1) < 1e-12: tot += w*T
        else: tot += w*lam[k]*(1-lam[k]**T)/(1-lam[k])
    return float(np.real(tot)) - s0*(1-s0**T)/(1-s0)
def root(T, al):
    lo, hi = 1e-9, 0.5
    flo = F_exact(T, lo, al)
    if (F_exact(T, hi, al) > 0) == (flo > 0): return None
    for _ in range(80):
        m = (lo+hi)/2; fm = F_exact(T, m, al)
        if (fm > 0) == (flo > 0): lo, flo = m, fm
        else: hi = m
    return (lo+hi)/2
for delta in (0.1, 0.02, 0.005, 0.001):
    R = Rc + delta
    al = R*(1-s)*be
    pred = -(1/be)*math.log(1 - Rc/R)
    row = []
    for T in (10**4, 10**6):
        p = root(T, al)
        row.append((T, None if p is None else round(p*T, 4)))
    print(f'delta={delta}: R={R:.4f}, supercritical prediction beta*x*={pred:.4f}, numeric p*T {row}')
