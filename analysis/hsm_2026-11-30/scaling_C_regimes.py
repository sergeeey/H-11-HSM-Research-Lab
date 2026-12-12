"""Growth regimes of lifetime in n for count-chain organizations (03.12.2026). Protocol: P6-P8.

Model M2 (mutual repair, complete graph, symmetric):
  state X in {0..n} = number of functional components; 0 = dead (absorbing).
  repaired r_tot = min(n - X, b + R), R ~ Bin(k(X), rho), k(X) = X ('lin') or floor(sqrt X) ('sqrt'),
             or R = 0 ('none').
  Pre-damage count M = X + r_tot; next X' ~ Bin(M, q), q = 1 - p.
  Optional common cause: with prob s all components die (X' = 0) before the normal step.

Lifetime from full health E_n = E[T | X_0 = n] from the linear system (I - Q) E = 1 on states 1..n.
Critical value for pure linear repair (b = 0): mean drift m(x) = q(1+rho) x  =>  rho_c = p/q.

Run: `python scaling_C_regimes.py`
"""

import math

import mpmath as mp

mp.mp.dps = 120


def build_P(n, b, rho, kind, p, s=mp.mpf(0)):
    q = 1 - p
    # Bq[M][Y] = P(Bin(M,q) = Y)
    Bq = [[mp.binomial(M, Y) * q**Y * p ** (M - Y) for Y in range(M + 1)] for M in range(n + 1)]
    P = [[mp.mpf(0)] * (n + 1) for _ in range(n + 1)]
    P[0][0] = mp.mpf(1)
    for X in range(1, n + 1):
        if kind == "lin":
            k = X
        elif kind == "sqrt":
            k = int(math.isqrt(X))
        else:
            k = 0
        # distribution of R ~ Bin(k, rho)
        if k == 0:
            pr_R = {0: mp.mpf(1)}
        else:
            pr_R = {r: mp.binomial(k, r) * rho**r * (1 - rho) ** (k - r) for r in range(k + 1)}
        row = [mp.mpf(0)] * (n + 1)
        for r, pr in pr_R.items():
            rep = min(n - X, b + r)
            M = X + rep
            for Y in range(M + 1):
                row[Y] += pr * Bq[M][Y]
        for Y in range(n + 1):
            P[X][Y] = (1 - s) * row[Y]
        P[X][0] += s
    return P


def lifetime_full(n, b, rho, kind, p, s=mp.mpf(0)):
    # WHY: E_n <= p^(-n) (Theorem C), so the solution can reach 10^(n*log10(1/p)); the linear
    # system needs at least that many guard digits (E50/E54). Precision is only raised, never lowered.
    need = int(n * float(mp.log10(1 / mp.mpf(p)))) + 40
    if mp.mp.dps < need:
        mp.mp.dps = need
    P = build_P(n, b, rho, kind, p, s)
    A = mp.matrix(n, n)
    for X in range(1, n + 1):
        i = X - 1
        A[i, i] = 1
        for Y in range(1, n + 1):
            A[i, Y - 1] -= P[X][Y]
    h = mp.lu_solve(A, mp.matrix([1] * n))
    return h[n - 1]


FAMILIES = [
    # name, b, rho, kind, predicted regime (protocol P6-P7)
    ("none_b0", 0, 0, "none", "log n? (no repair: pure decay)"),
    ("sat_b1_none", 1, 0, "none", "saturation (constant repair)"),
    ("lin_sub_b0", 0, "0.03", "lin", "log n (subcritical)"),
    ("lin_crit_b0", 0, "p/q", "lin", "polynomial (critical)"),
    ("lin_sup_b0", 0, "0.10", "lin", "exponential, rate ln(1/p)"),
    ("imm_sub_b1", 1, "0.03", "lin", "saturation"),
    ("imm_crit_b1", 1, "p/q", "lin", "exponential (drift qb>0 at criticality)"),
    ("imm_sup_b1", 1, "0.10", "lin", "exponential"),
    ("sqrt_b1", 1, "0.5", "sqrt", "saturation (sublinear repair)"),
]


def main():
    p = mp.mpf("0.05")
    q = 1 - p
    rho_c = p / q
    print(
        f"p={p}, q={q}, rho_c = p/q = {mp.nstr(rho_c, 10)}, ln(1/p) = {mp.nstr(mp.log(1 / p), 8)}"
    )
    ns = [6, 10, 14, 18, 24, 30, 36, 42, 48]
    for name, b, rho, kind, pred in FAMILIES:
        r = rho_c if rho == "p/q" else (mp.mpf(rho) if isinstance(rho, str) else mp.mpf(rho))
        vals = []
        for n in ns:
            vals.append(lifetime_full(n, b, r, kind, p))
        print(f"\n== {name}: b={b}, rho={mp.nstr(r, 6)}, kind={kind}; predicted: {pred} ==")
        for n, e in zip(ns, vals):
            print(f"   n={n:3d}  E={mp.nstr(e, 8)}  lnE={mp.nstr(mp.log(e), 8)}")
        # local exponents at the largest n pair
        n1, n2 = ns[-2], ns[-1]
        e1, e2 = vals[-2], vals[-1]
        dlnE_dn = (mp.log(e2) - mp.log(e1)) / (n2 - n1)
        dlnE_dlnn = (mp.log(e2) - mp.log(e1)) / (mp.log(n2) - mp.log(n1))
        print(
            f"   local: dlnE/dn = {mp.nstr(dlnE_dn, 6)} (exp. regime -> {mp.nstr(mp.log(1 / p), 6)}),"
            f"  dlnE/dln n = {mp.nstr(dlnE_dlnn, 6)} (power-law exponent)"
        )


if __name__ == "__main__":
    main()
