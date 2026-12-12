"""Checks for the dynamic VOI model (voi_dynamic.py).
1. d = 0 limit: forced diagnosis should only hurt (ICF-L01 type); optimal VOI should be 0.
2. Candidate sign rule for forced diagnosis: sign(F) vs sign(a*r*d - q) on a small grid.
"""

from fractions import Fraction as Fr

from voi_dynamic import solve

print("1. d = 0 (no natural degradation):")
for q in (Fr(1, 10), Fr(3, 10)):
    for ar in (Fr(1, 4), Fr(9, 10)):
        for T in (2, 4):
            vo = solve(T, Fr(0), q, Fr(1), ar)
            vn = solve(T, Fr(0), q, Fr(1), ar, forced=0)
            vf = solve(T, Fr(0), q, Fr(1), ar, forced=1)
            print(f"   q={q} ar={ar} T={T}: VOI_opt={float(vo - vn):+.4f} F={float(vf - vn):+.4f}")

print("2. candidate sign rule sign(F) = sign(ar*d - q):")
agree = tot = 0
bad = []
for T in (2, 4):
    for d in (Fr(1, 20), Fr(1, 10), Fr(1, 5)):
        for q in (Fr(1, 50), Fr(1, 10), Fr(3, 10)):
            for ar in (Fr(1, 4), Fr(1, 2), Fr(9, 10)):
                vn = solve(T, d, q, Fr(1), ar, forced=0)
                vf = solve(T, d, q, Fr(1), ar, forced=1)
                F = vf - vn
                pred = ar * d - q
                tot += 1
                if (F > 0) == (pred > 0):
                    agree += 1
                else:
                    bad.append((T, str(d), str(q), str(ar), float(F)))
print(f"   agree {agree} of {tot}; disagreements (first 6): {bad[:6]}")
