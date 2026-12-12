"""General transient limit for the family (02.12.2026).
Family: G stays s, G->D1 with 1-s; D1->G alpha*p, D1->D2 beta*p, D1 stays 1-(alpha+beta)p;
D2->D1 gamma*p^2, D2 stays 1-gamma*p^2. p = x/T. Baseline: natural chain with G stay s0 (no repair), sum s0^t.
Derivation (exact balance): S = sum_{t=1..T} g(t) = [s(1-g(T)) + alpha*p*A]/(1-s), A = sum_{t<T} a(t);
the pool h=g+a leaks at rate beta*p (its only exit), so p*sum h -> (1-exp(-beta x))/beta and p*A -> same.
Predicted limit: phi(x) = [s + (alpha/beta)(1-exp(-beta x))]/(1-s) - s0/(1-s0).
Test: T*|F(T,x/T) - phi(x)| bounded in T for several (s, alpha, beta, gamma, s0).
"""

import math

import numpy as np


def F(T, x, s, al, be, ga, s0):
    p = x / T
    P = np.array(
        [
            [s, 1 - s, 0.0],
            [al * p, 1 - (al + be) * p, be * p],
            [0.0, ga * p * p, 1 - ga * p * p],
        ]
    )
    v = np.array([1.0, 0.0, 0.0])
    S = 0.0
    for _ in range(T):
        v = v @ P
        S += v[0]
    return S - sum(s0**t for t in range(1, T + 1))


def phi(x, s, al, be, s0):
    return (s + (al / be) * (1 - math.exp(-be * x))) / (1 - s) - s0 / (1 - s0)


cases = [
    ("original (s=1/2, al=be=1, s0=0.6)", 0.5, 1.0, 1.0, 1.0, 0.6),
    ("s=0.3, al=2, be=0.5", 0.3, 2.0, 0.5, 1.0, 0.6),
    ("s=0.7, al=0.5, be=2", 0.7, 0.5, 2.0, 1.0, 0.6),
    ("s=0.5, al=3, be=1, s0=0.8", 0.5, 3.0, 1.0, 1.0, 0.8),
]
for name, s, al, be, ga, s0 in cases:
    print(name)
    for x in (0.5, 1.0, 2.0):
        vals = [(T, F(T, x, s, al, be, ga, s0)) for T in (2000, 20000)]
        pr = phi(x, s, al, be, s0)
        print(
            f"  x={x}: predicted {pr:.6f}; "
            + "; ".join(f"T={T}: F={v:.6f}, T*|F-phi|={T * abs(v - pr):.3f}" for T, v in vals)
        )
