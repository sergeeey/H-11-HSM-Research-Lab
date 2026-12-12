"""Checks for the temporal theorems (01.12.2026). Model: nu = 1-d, mu = nu*(1-q-p), p = a*r in (0,1].

Objects:
  pi_t(p)   : P(G at t) under always-diagnose, pi_0 = 1, pi_{t+1} = mu*pi_t + p
  D_t(p)    : d pi_t / dp,  D_0 = 0, D_{t+1} = mu*D_t + 1 - nu*pi_t     (since d mu/dp = -nu)
  F(T;p)    = sum_{t=1..T} (pi_t - nu^t)

Theorem M (monotonicity, region mu >= 0, i.e. p <= 1-q):
  if p <= 1-q then D_t >= 0 for all t and F(T;.) is strictly increasing on [0, 1-q].
  Proof: D_1 = 1 - nu = d > 0; D_{t+1} = mu D_t + (1 - nu pi_t) >= 0 since mu >= 0, D_t >= 0,
  pi_t <= 1 gives 1 - nu pi_t >= 1 - nu = d > 0. Hence dF/dp = sum_t D_t >= d > 0.
Checks here: (i) D_t >= 0 on mu >= 0 over a grid; (ii) show where D_t < 0 can occur (mu < 0);
(iii) F(T;0) < 0 and criterion for a root in mu >= 0: F(T;1-q) > 0  <=>  T(1-q) > nu(1-nu^T)/d;
(iv) critical horizon T_first (first T with a sign change on (0,1]) against the criterion;
(v) small-d scaling: d * T_first -> tau*(q), tau* the unique positive root of tau(1-q) = 1 - exp(-tau).
"""

import math


def chain(T, p, d, q):
    nu = 1 - d
    mu = nu * (1 - q - p)
    pi = 1.0
    Ds = 0.0  # D_t
    F = 0.0
    neg_D = False
    for t in range(1, T + 1):
        Ds_new = mu * Ds + 1 - nu * pi
        pi = mu * pi + p
        F += pi - nu**t
        if t >= 1 and Ds_new < -1e-15:
            neg_D = True
        Ds = Ds_new
    return F, Ds, neg_D


def F(T, p, d, q):
    return chain(T, p, d, q)[0]


def F_dp(T, p, d, q, h=1e-6):
    return (F(T, p + h, d, q) - F(T, p - h, d, q)) / (2 * h)


print("(i) D_t >= 0 on mu >= 0 (p <= 1-q) over a grid, and F increasing there")
viol_D = 0
viol_inc = 0
n = 0
for T in range(1, 21):
    for d in (0.02, 0.1, 0.3, 0.6, 0.9):
        for q in (0.02, 0.2, 0.5, 0.8):
            for k in range(1, 40):
                p = (1 - q) * k / 40
                n += 1
                # D_t for this p
                nu = 1 - d
                mu = nu * (1 - q - p)
                assert mu >= -1e-12
                # track min of D_t along the path
                pi = 1.0
                Dt = 0.0
                for t in range(1, T + 1):
                    Dt = mu * Dt + 1 - nu * pi
                    pi = mu * pi + p
                    if Dt < -1e-12:
                        viol_D += 1
                        break
                if F_dp(T, p, d, q) < -1e-9:
                    viol_inc += 1
print(f"   points {n}; D_t<0 occurrences on mu>=0: {viol_D}; dF/dp<0 on mu>=0: {viol_inc}")

print("(ii) D_t < 0 on mu < 0 (p > 1-q): does it occur?")
found = 0
examples = []
for T in range(1, 21):
    for d in (0.02, 0.1, 0.3, 0.6, 0.9):
        for q in (0.02, 0.2, 0.5, 0.8):
            for k in range(1, 40):
                p = (1 - q) + (q) * k / 40
                if p > 1:
                    continue
                _, _, neg = chain(T, p, d, q)
                if neg:
                    found += 1
                    if len(examples) < 3:
                        examples.append((T, d, q, round(p, 4)))
print(f"   negative D_t occurs on mu<0 in {found} grid points; examples (T,d,q,p): {examples}")

print("(iii) F(T;0) < 0 always; root in mu>=0 iff F(T;1-q) > 0 iff T(1-q) > nu(1-nu^T)/d")
ok = True
for T in range(1, 31):
    for d in (0.02, 0.1, 0.3, 0.6, 0.9):
        for q in (0.02, 0.2, 0.5, 0.8):
            nu = 1 - d
            lhs = F(T, 1 - q, d, q)
            crit = T * (1 - q) - nu * (1 - nu**T) / d
            if (lhs > 1e-12) != (crit > 1e-12):
                ok = False
            if F(T, 0.0, d, q) >= 0:
                ok = False
print("   identity F(T;1-q) = T(1-q) - nu(1-nu^T)/d and sign criterion hold on grid:", ok)

print("(iv) critical horizon: first T with a sign change on (0,1] vs criterion")


def has_root(T, d, q):
    return F(T, 1.0, d, q) > 0  # F(T;0)<0 and monotone on mu>=0; check sign at p=1 for existence


def T_first(d, q, Tmax=2000):
    for T in range(1, Tmax + 1):
        if F(T, 1.0, d, q) > 0:
            return T
    return None


def T_crit_criterion(d, q, Tmax=2000):
    for T in range(1, Tmax + 1):
        nu = 1 - d
        if T * (1 - q) - nu * (1 - nu**T) / d > 0:
            return T
    return None


agree = 0
tot = 0
diffs = []
for d in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
    for q in (0.02, 0.1, 0.2, 0.3, 0.5, 0.8):
        tot += 1
        a = T_first(d, q)
        b = T_crit_criterion(d, q)
        if a == b:
            agree += 1
        else:
            diffs.append((d, q, a, b))
print(
    f"   cells {tot}: T_first == criterion in {agree}; differing cells (d,q,T_first,T_mu>=0): {diffs[:8]}"
)

print("(v) scaling d*T_first vs tau*(q) (tau*: tau(1-q) = 1-exp(-tau))")


def tau_star(q):
    lo, hi = 1e-9, 50.0
    f = lambda t: t * (1 - q) - (1 - math.exp(-t))  # noqa: E731
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


for q in (0.1, 0.3, 0.5):
    ts = tau_star(q)
    row = []
    for d in (0.1, 0.05, 0.02, 0.01):
        Tf = T_first(d, q, Tmax=20000)
        row.append((d, Tf, round(d * Tf, 4) if Tf else None))
    print(f"   q={q}: tau*={ts:.5f}; (d, T_first, d*T_first): {row}")
