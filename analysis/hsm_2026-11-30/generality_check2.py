"""Refined generality tests (02.12.2026).

Replaces grid-tolerance corner tests with exact corner criteria.

Corner test (3-state discrete and continuous, allocation r2 in [0, S]):
    the maximum is at r2 = S iff f(S) >= f(S - delta) for all small delta (monotone at the corner).
    We bisect on e for the first e where this holds, using a fine bracket.

G1  discrete-time 3-state chain, probabilities = h * rates, threshold e/S as h -> 0 (-> phi?).
G2  continuous 4-state chain, corner r3 = S, threshold e/S (is it phi?), fine simplex grid
    around the corner.

Run:  python generality_check2.py
"""

import numpy as np

from continuous_check import PHI, discrete_piG, stationary
from generality_check import chain_generator, piG_chain


def corner3_discrete(d, e, S, eps=1e-6):
    f_S = discrete_piG(d, e, 0.0, S)  # r1 = 0, r2 = S
    f_m = discrete_piG(d, e, S * eps, S - S * eps)
    return f_S >= f_m - 1e-15


def corner3_continuous(d, e, S, eps=1e-6):
    f_S = piG_chain(d, [e], [0.0, S])  # r1 = 0? (chain with 2 deep entries not used here)
    return f_S


def threshold3_discrete(d, S, lo_ratio=0.2, hi_ratio=3.0, iters=50):
    lo, hi = lo_ratio * S, hi_ratio * S
    if not corner3_discrete(d, hi, S):
        return None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if corner3_discrete(d, mid, S):
            hi = mid
        else:
            lo = mid
    return hi


def corner4_is_max(d, e, S, n=120, tol=1e-12):
    """True iff the maximum of piG over the simplex r1+r2+r3=S is attained at r3 = S."""
    grid = np.linspace(0, S, n + 1)
    best_val, best_arg = -np.inf, None
    for r1 in grid:
        for r2 in grid:
            r3 = S - r1 - r2
            if r3 < -1e-12:
                continue
            r3 = max(r3, 0.0)
            v = piG_chain(d, [e, e], [r1, r2, r3])
            if v > best_val + tol:
                best_val, best_arg = v, (r1, r2, r3)
    return best_arg[2] > S - 1e-9, best_arg


def threshold4(d, S, lo, hi, iters=16):
    ok_hi, _ = corner4_is_max(d, hi, S)
    if not ok_hi:
        return None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ok, _ = corner4_is_max(d, mid, S)
        if ok:
            hi = mid
        else:
            lo = mid
    return hi


if __name__ == "__main__":
    print("== G1. discrete-time 3-state threshold e/S with h-scaled probabilities ==")
    d_rate, S_rate = 0.3, 1.0
    for h in (0.2, 0.1, 0.05, 0.02, 0.01):
        dh, Sh = d_rate * h, S_rate * h
        t = threshold3_discrete(dh, Sh)
        print(f"   h={h:5.2f}: threshold e/S = {t / Sh:.6f}   (golden ratio {PHI:.6f})")

    print("\n== G2. continuous 4-state chain: threshold e/S for corner r3=S ==")
    S = 1.0
    for d in (0.3, 1.0):
        t = threshold4(d, S, lo=1.0, hi=3.0, iters=16)
        if t is None:
            print(f"   d={d}: corner not reached in bracket")
        else:
            print(f"   d={d}: threshold e/S = {t:.5f}   (3-state golden ratio {PHI:.5f})")
