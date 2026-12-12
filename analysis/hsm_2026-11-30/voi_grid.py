"""Grid over (T, d, q, ar) for voi_dynamic model. Exact Fractions.
Records: forced-diagnosis effect F = V_forced - V_nodiag (sign), and whether the optimal policy
uses diagnosis (VOI_opt > 0). a and r are split so that only the product ar enters (set a = 1).
"""

from fractions import Fraction as Fr

from voi_dynamic import solve

rows = []
for T in (2, 3, 4, 6):
    for d in (Fr(1, 20), Fr(1, 10), Fr(1, 5)):
        for q in (Fr(1, 50), Fr(1, 10), Fr(3, 10)):
            for ar in (Fr(1, 4), Fr(1, 2), Fr(9, 10)):
                a, r = Fr(1), ar
                vo = solve(T, d, q, a, r)
                vn = solve(T, d, q, a, r, forced=0)
                vf = solve(T, d, q, a, r, forced=1)
                F = vf - vn
                rows.append((T, d, q, ar, F, vo - vn))

neg = [x for x in rows if x[4] < 0]
pos = [x for x in rows if x[4] > 0]
zer = [x for x in rows if x[4] == 0]
print(
    f"cells: {len(rows)}; forced diagnosis hurts (F<0): {len(neg)}; helps (F>0): {len(pos)}; neutral: {len(zer)}"
)
print("optimal uses diagnosis (VOI_opt>0) in:", sum(1 for x in rows if x[5] > 0), "cells")
print("forced helps somewhere:", [(str(x[0]), str(x[1]), str(x[2]), str(x[3])) for x in pos[:8]])
# Is forced helpful only at small damage q with big repair? report extremes
print("example forced helps cells (T,d,q,ar,F):")
for x in pos[:5]:
    print("  ", x[0], str(x[1]), str(x[2]), str(x[3]), float(x[4]))
