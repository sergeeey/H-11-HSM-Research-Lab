"""Numerical check of Theorem 1 at horizon T=2 (02.12.2026).

Predicted: at T=2 the best word is repair-free for r1 < r* = 4/7 (all splits tie),
and the repair word wins for r1 > r*. Here d0=1/5, eta=1/10 (d1=3/10), e0=3/10 (irrelevant at T=2),
K=2, full repair. Uses fmax_float from horizon_threshold.py.

Run:  python check_T2_threshold.py
"""

from fractions import Fraction as F

from horizon_threshold import fmax_float


if __name__ == "__main__":
    d0, eta, e0 = F(1, 5), F(1, 10), F(3, 10)
    rstar = F(4, 7)
    for s in (F(1, 2), F(5, 6)):
        print(f"s={s} (r* = {rstar} = {float(rstar):.4f})")
        for r1 in [F(0), s / 4, s / 2, s]:
            r2 = s - r1
            val = fmax_float(2, (d0, eta, e0, r1, r2), 2)
            print(f"   r1={str(r1):>6}  Fmax(T=2)={val:.6f}")
