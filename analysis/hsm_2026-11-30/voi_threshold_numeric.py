"""Numerical sign threshold p*(T, d, q) for F(T) = V_always - V_nodiag (a = 1, p = a*r).
Method: exact Fraction chain sums (same model as voi_threshold.py), bisection on p in [0, 1].
Checks: (i) T=1 closed form p* = q(1-d)/d; (ii) agreement with voi_dynamic.solve at sample points.
"""

from fractions import Fraction as Fr

from voi_dynamic import solve


def F_chain(T, d, q, p):
    alpha = (1 - d) * (1 - q) + d * p
    g, b = Fr(1), Fr(0)  # start in G
    total_always = Fr(0)
    total_never = Fr(0)
    for _ in range(T):
        g, b = alpha * g + p * b, (1 - alpha) * g + (1 - p) * b
        total_always += g
        total_never += (1 - d) ** (_ + 1)
    return total_always - total_never


def threshold(T, d, q, iters=60):
    lo, hi = Fr(0), Fr(1)
    f_lo, f_hi = F_chain(T, d, q, lo), F_chain(T, d, q, hi)
    if (f_lo > 0) == (f_hi > 0):
        return None  # no sign change in [0,1]
    for _ in range(iters):
        mid = (lo + hi) / 2
        if (F_chain(T, d, q, mid) > 0) == (f_lo > 0):
            lo, f_lo = mid, F_chain(T, d, q, mid)
        else:
            hi = mid
    return (lo + hi) / 2


if __name__ == "__main__":
    print("(i) T=1 check: numeric threshold vs q(1-d)/d")
    for d, q in [(Fr(1, 10), Fr(1, 10)), (Fr(1, 5), Fr(3, 10)), (Fr(1, 20), Fr(1, 50))]:
        num = threshold(1, d, q)
        closed = q * (1 - d) / d
        shown = "no root in [0,1]" if num is None else f"{float(num):.6f}"
        print(f"   d={d} q={q}: numeric={shown} closed={float(closed):.6f}")
    print("(ii) DP agreement (voi_dynamic.solve vs chain) at sample points")
    for T in (2, 3):
        for d, q, p in [(Fr(1, 10), Fr(1, 10), Fr(9, 10)), (Fr(1, 5), Fr(1, 10), Fr(1, 2))]:
            dp_F = solve(T, d, q, Fr(1), p, forced=1) - solve(T, d, q, Fr(1), p, forced=0)
            print(
                f"   T={T} d={d} q={q} p={p}: DP F={float(dp_F):+.6f} chain F={float(F_chain(T, d, q, p)):+.6f}"
            )
    print("(iii) thresholds p*(T) on a grid")
    for T in (1, 2, 3, 4):
        for d in (Fr(1, 20), Fr(1, 10), Fr(1, 5)):
            row = []
            for q in (Fr(1, 50), Fr(1, 10), Fr(3, 10)):
                t = threshold(T, d, q)
                row.append("none" if t is None else f"{float(t):.4f}")
            print(f"   T={T} d={d}: q=1/50,1/10,3/10 -> p* = {row}")
