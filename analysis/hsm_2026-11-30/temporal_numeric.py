"""Numerical study of the diagnostic-utility threshold p*(T; d, q) (temporal laws, 01.12.2026).

Model (a = 1, p = a*r): nu = 1-d, mu = nu*(1-q-p), Delta(t) = p(1-mu^t)/(1-mu) + mu^t - nu^t, F(T) = sum Delta(t).
Floating-point (double) with bisection; checks:
 A. existence / uniqueness of the sign change of F(T;.) on p in (0,1]; monotonicity of F in p
 B. monotonicity of p*(T) in T, for large T (up to 400)
 C. asymptotics: T * p*(T) versus the conjecture p*(T) ~ C/T with C = q(1-d)/d
 D. region mu < 0 (p > 1-q): sign pattern of F
"""

import math


def delta(t, p, d, q):
    nu = 1 - d
    mu = nu * (1 - q - p)
    if abs(1 - mu) < 1e-15:
        geo = t
    else:
        geo = (1 - mu**t) / (1 - mu)
    return p * geo + mu**t - nu**t


def F(T, p, d, q):
    return sum(delta(t, p, d, q) for t in range(1, T + 1))


def sign_changes(T, d, q, n=4000):
    xs = [i / n for i in range(1, n + 1)]
    vals = [F(T, x, d, q) for x in xs]
    changes = []
    for i in range(1, len(xs)):
        if (vals[i] > 0) != (vals[i - 1] > 0):
            changes.append(xs[i])
    return changes


def threshold(T, d, q):
    lo, hi = 0.0, 1.0
    flo = F(T, lo, d, q) if lo > 0 else F(T, 1e-12, d, q)
    fhi = F(T, hi, d, q)
    if (flo > 0) == (fhi > 0):
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        fm = F(T, mid, d, q)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2


def monotone_in_p(T, d, q, n=2000):
    xs = [i / n for i in range(0, n + 1)]
    vals = [F(T, x, d, q) for x in xs]
    return all(vals[i + 1] >= vals[i] - 1e-12 for i in range(len(vals) - 1))


print("A. sign changes and monotonicity in p (T = 1..30, grid d, q)")
bad_unique = []
bad_mono = []
checked = 0
for T in range(1, 31):
    for d in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        for q in (0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8):
            checked += 1
            ch = sign_changes(T, d, q, n=800)
            if len(ch) > 1:
                bad_unique.append((T, d, q, len(ch)))
            if not monotone_in_p(T, d, q, n=800):
                bad_mono.append((T, d, q))
print(
    f"   cells {checked}; cells with >1 sign change on (0,1]: {len(bad_unique)}; cells where F not increasing in p: {len(bad_mono)}"
)
if bad_unique:
    print("   examples (>1 change):", bad_unique[:6])
if bad_mono:
    print("   examples (not monotone):", bad_mono[:6])

print("B. monotonicity of p*(T) in T (T = 1..400)")
for d, q in [(0.2, 0.1), (0.1, 0.1), (0.5, 0.5), (0.05, 0.3)]:
    seq = [threshold(T, d, q) for T in range(1, 401)]
    seq = [s for s in seq if s is not None]
    dec = all(seq[i + 1] <= seq[i] + 1e-12 for i in range(len(seq) - 1))
    print(
        f"   d={d} q={q}: p*(1)={seq[0]:.6f}, p*(400)={seq[-1]:.6f}, nonincreasing={dec}, len={len(seq)}"
    )

print("C. asymptotics: T*p*(T) vs C = q(1-d)/d  (= p*(1))")
for d, q in [(0.2, 0.1), (0.1, 0.1), (0.5, 0.5), (0.05, 0.3)]:
    C = q * (1 - d) / d
    row = []
    for T in (1, 2, 5, 10, 50, 100, 200, 400):
        s = threshold(T, d, q)
        row.append((T, None if s is None else round(T * s, 5)))
    print(f"   d={d} q={q}: C={C:.5f}; T*p*(T) at T:", row)

print("D. region mu < 0 (p > 1-q): F sign pattern for T = 1..6")
for d, q in [(0.1, 0.5), (0.2, 0.6), (0.05, 0.8)]:
    pats = []
    for T in range(1, 7):
        s = threshold(T, d, q)
        pats.append((T, None if s is None else round(s, 5)))
    print(f"   d={d} q={q}: 1-q={1 - q:.2f}, thresholds:", pats)
