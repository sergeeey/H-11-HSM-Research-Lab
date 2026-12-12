"""Audit of the analytic proof of F(T,x/T) -> -1/2 + 2(1-exp(-x)) (02.12.2026).
States G, D1 (a), D2 (b); P = [[1/2,1/2,0],[p,1-2p,p],[0,p^2,1-p^2]]; g(0)=1, a(0)=b(0)=0.
Checks of the proof's identities and bounds for T in {1e3,1e4,1e5}, x in {0.5,1,2,3}:
 (1) g(t+1) = g/2 + p a(t)
 (2) sum_{t=1..T} g(t) = 1 - g(T) + 2p sum_{t=0..T-1} a(t)
 (3) h(t+1) = (1-p) h(t) + p g(t) + p^2 b(t),  h = g + a
 (4) sum_{t=1..T} g(t) <= 2 + 2pT   (claimed bound)
 (5) g(T) <= 2^{-T} + 2p            (claimed bound)
 (6) sup_t |h(t) - (1-p)^t| * T     (should be bounded: claimed O(1/T))
 (7) T * |F(T,x/T) - phi(x)|, phi(x) = -1/2 + 2(1-e^{-x})  (should be bounded in T)
"""

import math

import numpy as np


def run(T, x):
    p = x / T
    P = np.array([[0.5, 0.5, 0.0], [p, 1 - 2 * p, p], [0.0, p * p, 1 - p * p]])
    v = np.array([1.0, 0.0, 0.0])
    G = [v[0]]
    A = [v[1]]
    Bv = [v[2]]
    for _ in range(T):
        v = v @ P
        G.append(v[0])
        A.append(v[1])
        Bv.append(v[2])
    g = np.array(G)
    a = np.array(A)
    b = np.array(Bv)
    h = g + a
    # (1)
    err1 = max(abs(g[t + 1] - (g[t] / 2 + p * a[t])) for t in range(T))
    # (2)
    lhs2 = g[1 : T + 1].sum()
    rhs2 = 1 - g[T] + 2 * p * a[0:T].sum()
    err2 = abs(lhs2 - rhs2)
    # (3)
    err3 = max(abs(h[t + 1] - ((1 - p) * h[t] + p * g[t] + p * p * b[t])) for t in range(T))
    # (4)
    bound4 = 2 + 2 * p * T
    ok4 = lhs2 <= bound4
    # (5)
    ok5 = g[T] <= 2.0 ** (-T) + 2 * p
    # (6)
    sup6 = max(abs(h[t] - (1 - p) ** t) for t in range(T + 1)) * T
    # (7)
    F = lhs2 - sum(0.6**t for t in range(1, T + 1))
    phi = -0.5 + 2 * (1 - math.exp(-x))
    dev7 = T * abs(F - phi)
    return dict(err1=err1, err2=err2, err3=err3, ok4=ok4, ok5=ok5, sup6=sup6, dev7=dev7)


for x in (0.5, 1.0, 2.0, 3.0):
    print(f"x={x}")
    for T in (1000, 10000, 100000):
        r = run(T, x)
        print(
            f"  T={T}: |(1)|={r['err1']:.1e} |(2)|={r['err2']:.1e} |(3)|={r['err3']:.1e} "
            f"(4)ok={r['ok4']} (5)ok={r['ok5']} T*sup|h-(1-p)^t|={r['sup6']:.3f} T*|F-phi|={r['dev7']:.3f}"
        )
