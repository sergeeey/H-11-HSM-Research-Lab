"""Supercritical rate of the mutual-repair count chain vs a closed-form candidate (03.12.2026).

Candidate (from advisor review; NOT derived yet): r(rho) = -ln c(rho), where c is the smaller root in (0,1)
of  c = p + q c (1 - rho + rho c),  i.e.  q rho c^2 - (1 - q(1-rho)) c + p = 0.
Properties checked analytically: c = p/q at rho=1 (r = ln(q/p) = ln 19); c -> p as rho -> infinity
(r -> ln(1/p), the universal bound of Theorem C); c < 1 exists iff q(1+rho) > 1, i.e. rho > rho_c = p/q.

Numerical test: E_n from scaling_C.lifetime_full (auto precision: dps >= n log10(1/p) + 40).
Two diagnostics: (i) local rate dlnE/dn -> r; (ii) ln E_n + n*ln c(rho) should tend to a constant.

Note: the naive lineage (Galton-Watson) extinction of the offspring law implied by the code,
xi = Bin(1,q) + Bin(1,rho)*Bin(1,q), gives r_GW(0.3) = 2.29 (computed by hand), which does NOT match;
the candidate matches. The mechanism is therefore not yet understood (see report).

Run: `python scaling_G_rate_closed_form.py`
"""

import mpmath as mp

from scaling_C_regimes import lifetime_full

mp.mp.dps = 60


def c_root(rho, p):
    q = 1 - p
    A = q * rho
    B = 1 - q * (1 - rho)
    disc = B * B - 4 * A * p
    return (B - mp.sqrt(disc)) / (2 * A)


def main():
    p = mp.mpf("0.05")
    print(f"p={p}, universal bound ln(1/p)={mp.nstr(mp.log(1 / p), 8)}")
    for rho_s in ("0.3", "1.0", "2.0"):
        rho = mp.mpf(rho_s)
        c = c_root(rho, p)
        r_pred = -mp.log(c)
        print(f"\n== rho={rho_s}: c={mp.nstr(c, 10)}, predicted r=-ln c={mp.nstr(r_pred, 10)} ==")
        ns = [24, 36, 48, 60]
        vals = []
        for n in ns:
            e = lifetime_full(n, 0, rho, "lin", p)
            vals.append(e)
            print(
                f"   n={n}: lnE={mp.nstr(mp.log(e), 12)}   lnE + n*ln c = {mp.nstr(mp.log(e) + n * mp.log(c), 10)}"
            )
        for i in range(len(ns) - 1):
            rate = (mp.log(vals[i + 1]) - mp.log(vals[i])) / (ns[i + 1] - ns[i])
            print(
                f"   local rate {ns[i]}->{ns[i + 1]}: {mp.nstr(rate, 10)}  (pred {mp.nstr(r_pred, 10)})"
            )


if __name__ == "__main__":
    main()
