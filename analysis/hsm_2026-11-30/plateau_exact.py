"""Plateau of the lifetime in n, via the functional-count chain (03.12.2026).

Complete-graph model, independent damage p per functional component per step, b repairs per step.
Let f = number of functional components. One step:
   repair:  f+ = min(f + b, n)            (repairs min(b, n-f) damaged components)
   damage:  f' ~ Bin(f+, 1 - p)           (each functional fails with prob p)
Death <=> f' = 0 (all components damaged). State 0 is absorbing.

Coupling/monotonicity claim (argued in the report, checked numerically here): E_n[T] is nondecreasing
in n and converges to the expected hitting time of 0 for the uncapped chain (f+ = f + b).
We compute the uncapped chain truncated at F (states above F are mapped to F; this only lengthens
life slightly and is checked by varying F).

Checks against capped values from count_plateau.py / count_precise.py:
   b=1: 8.0545e12 (n>=32), b=2: 5.8352e25 (n=64, not yet fully saturated -> expect >= that).

Run:  python plateau_exact.py
"""

import mpmath as mp

mp.mp.dps = 120


def uncapped_expected_hitting(b, p, F):
    """E[T] from f = b (healthy start has f = n >> b; we start from the state after first repair)."""
    p = mp.mpf(p)
    # states f = 1..F
    M = mp.matrix(F, F)
    for f in range(1, F + 1):
        M[f - 1, f - 1] = 1
    for f in range(1, F + 1):
        fp = min(f + b, F)  # truncation: cap at F
        for r in range(fp + 1):
            pr = mp.binomial(fp, r) * (1 - p) ** r * p ** (fp - r)
            # r = number still functional after damage
            if r >= 1:
                target = min(r, F)
                M[f - 1, target - 1] -= pr
    rhs = mp.matrix([1] * F)
    h = mp.lu_solve(M, rhs)
    return h  # h[f-1] = expected time to death from f functional


def capped_check(b, p, n):
    """Capped chain from the healthy state f=n, for comparison."""
    p = mp.mpf(p)
    M = mp.matrix(n, n)
    for f in range(1, n + 1):
        M[f - 1, f - 1] = 1
    for f in range(1, n + 1):
        fp = min(f + b, n)
        for r in range(1, fp + 1):
            pr = mp.binomial(fp, r) * (1 - p) ** r * p ** (fp - r)
            M[f - 1, r - 1] -= pr
    rhs = mp.matrix([1] * n)
    h = mp.lu_solve(M, rhs)
    return h[n - 1]


def main():
    p = 0.05
    print("== uncapped truncated chain: hitting time from f = top level (f = F) and from f = b ==")
    for b in (1, 2, 3):
        for F in (120, 200):
            h = uncapped_expected_hitting(b, p, F)
            print(
                f"   b={b} F={F}: from f=b -> {mp.nstr(h[b - 1], 8)}; from f=F -> {mp.nstr(h[F - 1], 8)}"
            )
    print("\n== capped chain from f=n (must match count_precise.py): ==")
    for b in (1, 2):
        for n in (32, 48, 64):
            print(f"   b={b} n={n}: {mp.nstr(capped_check(b, p, n), 8)}")
    print("\n== b=3: capped chain approaching the uncapped limit ==")
    for n in (64, 96, 128):
        print(f"   b=3 n={n}: {mp.nstr(capped_check(3, p, n), 8)}")


if __name__ == "__main__":
    main()
