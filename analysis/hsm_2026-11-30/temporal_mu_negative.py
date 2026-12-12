"""Sweep for monotonicity and uniqueness of F(T;p) on the region mu < 0 (p > 1-q), 01.12.2026.

D_t = d pi_t / dp: D_0 = 0, D_{t+1} = mu*D_t + 1 - nu*pi_t, pi_{t+1} = mu*pi_t + p, pi_0 = 1.
dF/dp = sum_{t=1..T} D_t.  We look for (a) D-sums < 0, i.e. dF/dp < 0 (non-monotone), and
(b) more than one sign change of F(T;.) on (0,1].
"""

import random

random.seed(7)


def path(T, p, d, q):
    nu = 1 - d
    mu = nu * (1 - q - p)
    pi = 1.0
    D = 0.0
    Dsum = 0.0
    F = 0.0
    for t in range(1, T + 1):
        D = mu * D + 1 - nu * pi
        pi = mu * pi + p
        Dsum += D
        F += pi - nu**t
    return F, Dsum


worst = (0.0, None)
n_neg = 0
n = 0
for _ in range(60000):
    T = random.randint(1, 60)
    d = random.choice(
        [random.uniform(0.001, 0.05), random.uniform(0.05, 0.5), random.uniform(0.5, 0.999)]
    )
    q = random.choice(
        [random.uniform(0.001, 0.2), random.uniform(0.2, 0.9), random.uniform(0.9, 0.999)]
    )
    p = random.uniform(max(1e-9, 1 - q), 1.0)  # region mu <= 0
    if p <= 1 - q:
        continue
    n += 1
    _, Ds = path(T, p, d, q)
    if Ds < 0:
        n_neg += 1
    if Ds < worst[0]:
        worst = (Ds, (T, d, q, p))

print(f"random points with mu<0: {n}; dF/dp < 0 at {n_neg} of them")
print(f"most negative dF/dp = {worst[0]:.6g} at (T,d,q,p) = {worst[1]}")

# multiple roots: sign changes of F(T;.) on (0,1]
multi = []
for T in range(1, 41):
    for d in (0.001, 0.01, 0.05, 0.2, 0.5, 0.9):
        for q in (0.01, 0.1, 0.3, 0.6, 0.9):
            prev = None
            changes = 0
            for k in range(1, 801):
                p = k / 800
                F, _ = path(T, p, d, q)
                s = F > 0
                if prev is not None and s != prev:
                    changes += 1
                prev = s
            if changes > 1:
                multi.append((T, d, q, changes))
print(f"grid cells with more than one sign change: {len(multi)}; examples: {multi[:5]}")
