"""High-precision lifetime for the complete-graph count chain (03.12.2026).

Why: death probabilities per step are ~p^n (1e-21 for n=16, p=0.05). In float64 the row sums
1 - (death) round to 1, so the linear solve loses all digits; the earlier plateau for large n
(count_scaling.py, E > 1e14) is therefore not trusted. Here the same chain is solved in
mpmath with 120 significant digits.

Run:  python count_precise.py
"""

import math

import mpmath as mp

mp.mp.dps = 120


def lifetime_precise(n, p, b):
    p = mp.mpf(p)
    living = list(range(n))
    M = mp.matrix(n, n)
    for k in living:
        M[k, k] = 1
    for k in living:
        m = min(b, k)
        k1 = k - m
        f = n - k1
        for r in range(f + 1):
            pr = mp.binomial(f, r) * p**r * (1 - p) ** (f - r)
            k2 = k1 + r
            if k2 < n:
                M[k, k2] -= pr
    rhs = mp.matrix([1] * n)
    h = mp.lu_solve(M, rhs)
    return h[0]


def main():
    p = 0.05
    print("== check: float results from count_chain.py for small n ==")
    for n, b in ((3, 1), (4, 1), (5, 1), (3, 2)):
        print(f"   n={n} b={b}: {float(lifetime_precise(n, p, b)):.2f}")
    print("\n== complete graph b=n: exact p^(-n) must hold ==")
    for n in (8, 16, 24):
        e = lifetime_precise(n, p, n)
        exact = mp.mpf(p) ** (-n)
        print(
            f"   n={n}: E={mp.nstr(e, 10)}, p^(-n)={mp.nstr(exact, 10)}, rel.diff={mp.nstr(abs(e / exact - 1), 3)}"
        )
    print("\n== fixed capacity b: ln E[T]/n and E[T] vs n (precise) ==")
    for b in (1, 2, 3):
        row = []
        for n in (6, 10, 16, 24, 32, 40):
            e = lifetime_precise(n, p, b)
            row.append(f"n={n}: E={mp.nstr(e, 4)}")
        print(f"   b={b}: " + "  ".join(row))
    print(f"   ln(1/p)={math.log(1 / p):.4f}")


if __name__ == "__main__":
    main()
