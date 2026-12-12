"""Checks for the elementary budget-diagnosis result and the deep-parameter scaling (02.12.2026).

(A) Two equiprobable types; a signal occurs only under type 2, independently with probability q per procedure.
    Brute force over all deterministic decision rules on the observation sequence (signal-times 1..n or none).
    Claim: min average error = 0.5 (1-q)^n.
(B) Budget: n_safe = min(H, floor((B-r)/b)); n_required = ceil(ln(2 delta)/ln(1-q)); worst-case consumption n_required*b.
(C) Deep parameter: the G-return event with horizon u/p has sensitivity O(p) to the deep rate g2.
    Measure N(p) ~ 1/Delta^2 and duration L(p) ~ N*E[len]; compare with p^-3 (censored) and with uncensored p^-2.
"""

import itertools
import math

import numpy as np


# ---------- (A) brute force ----------
def min_avg_error(n, q):
    # data: first signal index in 1..n, or None (no signal). Under type 1 there is never a signal.
    # P(data | type 2): first signal at k: (1-q)^(k-1) q ; none: (1-q)^n.
    # P(data | type 1): none with prob 1.
    outcomes = list(range(1, n + 1)) + [None]
    p2 = {k: (1 - q) ** (k - 1) * q for k in range(1, n + 1)}
    p2[None] = (1 - q) ** n
    p1 = {k: 0.0 for k in range(1, n + 1)}
    p1[None] = 1.0
    best = None
    for rule in itertools.product([1, 2], repeat=len(outcomes)):
        err = 0.0
        for o, dec in zip(outcomes, rule):
            # error if decide 2 under type 1 or decide 1 under type 2 (weights 1/2 each)
            if dec == 2:
                err += 0.5 * p1[o]
            else:
                err += 0.5 * p2[o]
        best = err if best is None else min(best, err)
    return best


print("(A) brute-force minimal average error vs 0.5(1-q)^n:")
for n in (1, 2, 3, 5, 8):
    for q in (0.1, 0.4, 0.7):
        bf = min_avg_error(n, q)
        cl = 0.5 * (1 - q) ** n
        print(f"   n={n}, q={q}: brute={bf:.10f}, formula={cl:.10f}, equal={abs(bf - cl) < 1e-12}")


# ---------- (B) budget ----------
def n_safe(H, B, r, b):
    return min(H, math.floor((B - r) / b))


def n_required(delta, q):
    if 2 * delta >= 1:
        return 0
    return math.ceil(math.log(2 * delta) / math.log(1 - q))


print("(B) budget example: B=10, r=3, b=0.5, H=100, q=0.3, delta=1e-3")
ns = n_safe(100, 10, 3, 0.5)
nr = n_required(1e-3, 0.3)
print(
    f"   n_safe={ns}, n_required={nr}, feasible={nr <= ns}; worst-case consumption = {nr * 0.5} vs available {10 - 3}"
)

# ---------- (C) deep parameter scaling in the family ----------
s, al, be, ga = 0.5, 0.25, 1.0, 1.0


def chain(p, bb, gg):
    return np.array(
        [[s, 1 - s, 0.0], [al * p, 1 - (al + bb) * p, bb * p], [0.0, gg * p * p, 1 - gg * p * p]]
    )


def event_prob_and_len(p, u, bb, gg):
    """From D1, probability to hit G within T=u/p, and E[min(tau,T)] (absorbing G)."""
    T = int(round(u / p))
    M = chain(p, bb, gg)
    v = np.array([0.0, 1.0, 0.0])
    hit = 0.0
    dur = 0.0
    for _ in range(T):
        dur += v.sum()
        new = v @ M
        hit += new[0]
        v = np.array([0.0, new[1], new[2]])
    return hit, dur


print("(C) deep parameter gD -> 2 gD at horizon u=1 (censored event): scaling with p")
rows = []
for p in (1e-2, 3e-3, 1e-3):
    q1, L1 = event_prob_and_len(p, 1.0, be, ga)
    q2, _ = event_prob_and_len(p, 1.0, be, 2 * ga)
    dQ = abs(q1 - q2)
    N = 4 * q1 * (1 - q1) / dQ**2
    L = N * L1
    rows.append((p, dQ, N, L))
    print(f"   p={p:.0e}: dQ={dQ:.3e}, N={N:.3e}, E[len]={L1:.3e}, L={L:.3e}")
ps = np.array([r[0] for r in rows])
for name, idx in (("dQ", 1), ("N", 2), ("L", 3)):
    v = np.array([r[idx] for r in rows])
    print(f"   local exponent of {name} vs p: {np.polyfit(np.log(ps), np.log(v), 1)[0]:.3f}")
print("   predicted: dQ ~ p (exp 1), N ~ p^-2 (exp -2), L ~ p^-3 (exp -3) for censored events")
print(
    "   uncensored full sojourn: mean D2 sojourn 1/(gD p^2) -> L ~ p^-2 (chain-rule bound) (analytic)"
)
