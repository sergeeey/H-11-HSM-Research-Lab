"""Fixed total repair capacity: unequal vs equalized split (02.12.2026).

Resource held fixed: total repair capacity s = r1 + r2 (physical budget of repair actions).
Organizations: split (r1, r2) = (t, s - t). Full repair; K fixed.
Theorem (RESULTS_structural_memory_2026-12-02c, Theorem 2): dim V = 3K+1 iff r1 != r2 and r2 != 0;
the equalized split r1 = r2 = s/2 is a degenerate point with dim V <= 2K+1.
Question: does equalization at fixed s reduce information cost AND change functional potential?

Run:  python capacity_split.py
"""

from fractions import Fraction as F

from resource_equiv import report


if __name__ == "__main__":
    d0, eta, e0 = F(1, 5), F(1, 10), F(3, 10)
    s = F(5, 6)  # fixed total repair capacity (base: 1/2 + 1/3)
    splits = [F(1, 6), F(1, 4), F(5, 12), F(1, 3), F(1, 2), F(2, 3), F(3, 4), F(5, 6)]
    for K in (2, 3):
        for T in (6, 8):
            print(f"== K={K}, T={T}, s=r1+r2={s} ==")
            for t in splits:
                r1, r2 = t, s - t
                tag = "EQUAL split" if r1 == r2 else ""
                report(f"r1={str(r1):>5} r2={str(r2):>5} {tag}", K, True, (d0, eta, e0, r1, r2), T)
            print()
