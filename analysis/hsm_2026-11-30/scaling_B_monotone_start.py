"""Monotonicity in n and dependence on start state (03.12.2026). Protocol prediction P4.

Capped chain M1: M = min(n, X + b), Y ~ Bin(M, q), death = absorption at 0.
Coupling argument (proof sketch to be written in report): with common uniforms U_1..U_n for the
survival of the i-th of the first M units, Y is nondecreasing in both X and n. Hence
X^(n) <= X^(n+1) pathwise, and T_n <= T_{n+1}. This script checks the numerical consequence.
"""

import mpmath as mp

mp.mp.dps = 100


def capped_E(n, b, p, x0):
    p = mp.mpf(p)
    q = 1 - p
    A = mp.matrix(n, n)
    for x in range(1, n + 1):
        i = x - 1
        A[i, i] = 1
        M = min(n, x + b)
        for y in range(1, n + 1):
            A[i, y - 1] -= mp.binomial(M, y) * q**y * p ** (M - y)
    h = mp.lu_solve(A, mp.matrix([1] * n))
    return h[x0 - 1]


def main():
    p = "0.05"
    for b in (1, 2):
        print(f"\n== b={b}, p={p}: E_n(x0) for capped chain ==")
        starts = [1, b]
        prev = {x0: None for x0 in starts}
        ok = {x0: True for x0 in starts}
        for n in (4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40):
            row = [f"n={n:2d}"]
            for x0 in starts:
                if x0 > n:
                    continue
                e = capped_E(n, b, p, x0)
                if prev[x0] is not None and e < prev[x0]:
                    ok[x0] = False
                prev[x0] = e
                row.append(f"E(x0={x0})={mp.nstr(e, 10)}")
            # start at full health (x0 = n): differs with n
            ef = capped_E(n, b, p, n)
            row.append(f"E(full x0=n)={mp.nstr(ef, 10)}")
            print("  " + "   ".join(row))
        print(f"  monotone in n (x0 fixed): {ok}")


if __name__ == "__main__":
    main()
