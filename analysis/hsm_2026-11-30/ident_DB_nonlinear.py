"""Nonlinear identifiability of damage D and benefit B from two observables.

Structural model (nonlinear):
  total      : h1(D, B) = (1 - D) * (1 + B)     (retained capacity times information benefit)
  damage_only: h2(D)    = D * (1 - D)           (quadratic damage measure, symmetric about D = 1/2)

Question 1 (local): Jacobian rank of (h1, h2) with respect to (D, B) at generic points.
Question 2 (global): number of (D, B) preimages of an observed (h1, h2), on
  (a) D in [0, 1], B >= 0 (no monotonicity restriction)
  (b) D in [0, 1/2], B >= 0 (restriction that D is below the symmetry point)
Exact arithmetic where possible; numerical root check for the quadratic.
"""

import random

import sympy as sp

D, B = sp.symbols("D B")
h1 = (1 - D) * (1 + B)
h2 = D * (1 - D)
J = sp.Matrix([[sp.diff(h1, D), sp.diff(h1, B)], [sp.diff(h2, D), sp.diff(h2, B)]])
print("Jacobian:", J)
print("det J =", sp.factor(J.det()))
# det vanishes where J is singular; generic points have rank 2
print(
    "rank 2 at (D,B)=(0.3,0.5):", J.subs({D: sp.Rational(3, 10), B: sp.Rational(1, 2)}).rank() == 2
)


def preimages(obs1, obs2, restrict_half):
    """Return all (D,B) with h1=obs1, h2=obs2 on the chosen domain. D solves D(1-D)=obs2."""
    sols = []
    # D(1-D) = obs2  ->  D^2 - D + obs2 = 0
    disc = 1 - 4 * obs2
    if disc < 0:
        return sols
    for sgn in (-1, 1):
        d = (1 + sgn * disc**0.5) / 2
        if d < -1e-12 or d > 1 + 1e-12:
            continue
        if restrict_half and d > 0.5 + 1e-12:
            continue
        if abs(1 - d) < 1e-12:
            continue
        b = obs1 / (1 - d) - 1
        if b >= -1e-12:
            sols.append((round(d, 6), round(b, 6)))
    # dedupe
    return sorted(set(sols))


# Explicit counterexample: a pair of distinct (D,B) with the same observables
d_a, b_a = 0.2, 0.5
o1 = (1 - d_a) * (1 + b_a)
o2 = d_a * (1 - d_a)
print("\ntrue (D,B) =", (d_a, b_a), "observables =", (round(o1, 6), round(o2, 6)))
print("preimages on [0,1]:    ", preimages(o1, o2, False))
print("preimages on [0,1/2]:  ", preimages(o1, o2, True))

# Random test: how often are there 2 preimages on [0,1] vs [0,1/2]?
random.seed(1)
cnt_full = cnt_half = trials = 0
for _ in range(20000):
    dt = random.uniform(0, 1)
    bt = random.uniform(0, 3)
    o1 = (1 - dt) * (1 + bt)
    o2 = dt * (1 - dt)
    trials += 1
    if len(preimages(o1, o2, False)) > 1:
        cnt_full += 1
    if len(preimages(o1, o2, True)) > 1:
        cnt_half += 1
print(
    f"\nrandom truths: share with >1 preimage on [0,1] = {cnt_full / trials:.3f}; on [0,1/2] = {cnt_half / trials:.3f}"
)
