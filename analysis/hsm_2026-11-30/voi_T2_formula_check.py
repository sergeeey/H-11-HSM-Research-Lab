"""Check the explicit T=2 threshold formula against the numeric bisection (voi_threshold_numeric.py).
F(2;p) = A p^2 + B p + C with
  A = d^2 - d,
  B = 2 d^2 q - 2 d^2 - 3 d q + 4 d + q,
  C = d^2 q^2 - 2 d^2 q - 2 d q^2 + 5 d q + q^2 - 3 q.
Root in (0,1) with the sign change: p*(2) = (B - sqrt(B^2 - 4AC)) / (2 d (1 - d)).
"""

from fractions import Fraction as Fr
import math

from voi_threshold_numeric import F_chain, threshold


def p2_formula(d, q):
    A = d * d - d
    B = 2 * d * d * q - 2 * d * d - 3 * d * q + 4 * d + q
    C = d * d * q * q - 2 * d * d * q - 2 * d * q * q + 5 * d * q + q * q - 3 * q
    disc = B * B - 4 * A * C
    if disc < 0:
        return None
    return (B - math.sqrt(disc)) / (2 * d * (1 - d))


worst = 0.0
cnt = 0
for d in (Fr(1, 20), Fr(1, 10), Fr(1, 5), Fr(3, 10)):
    for q in (Fr(1, 50), Fr(1, 10), Fr(3, 10)):
        num = threshold(2, d, q)
        form = p2_formula(float(d), float(q))
        if num is None and (form is None or not (0 <= form <= 1)):
            continue
        cnt += 1
        if num is None or form is None:
            print("mismatch (one side missing):", d, q, num, form)
            continue
        err = abs(float(num) - form)
        worst = max(worst, err)
        print(f"d={d} q={q}: numeric={float(num):.6f} formula={form:.6f}")
print(f"compared {cnt} cases; max abs error = {worst:.2e}")
