"""Larger-n runs for the growth regimes (03.12.2026). Uses scaling_C_regimes.lifetime_full.

Purpose: the n <= 48 run of scaling_C could not resolve plateaus whose level x* exceeds 48
(x* = q b / (1 - q(1+rho)) for linear repair; for sublinear repair x* ~ 125 at rho=0.5).
Also: supercritical rate r(rho) for several rho; common-cause cap E <= 1/s.

Run: `python scaling_D_large_n.py`  (output also to out_D.txt)
"""

import mpmath as mp

from scaling_C_regimes import lifetime_full

mp.mp.dps = 80


def show(label, b, rho, kind, p, s, ns):
    vals = []
    for n in ns:
        e = lifetime_full(n, b, rho, kind, p, s)
        vals.append(e)
        print(f"   {label} n={n:4d}  E={mp.nstr(e, 8)}  lnE={mp.nstr(mp.log(e), 8)}", flush=True)
    for i in range(len(ns) - 1):
        d = (mp.log(vals[i + 1]) - mp.log(vals[i])) / (ns[i + 1] - ns[i])
        print(f"      dlnE/dn [{ns[i]}->{ns[i + 1]}] = {mp.nstr(d, 6)}", flush=True)
    return vals


def main():
    p = mp.mpf("0.05")
    q = 1 - p
    rho_c = p / q
    print(f"rho_c = {mp.nstr(rho_c, 8)}, ln(1/p) = {mp.nstr(mp.log(1 / p), 8)}", flush=True)

    print("\n== (1) saturation check, b=1, linear rho=0.03 (level x*=qb/(1-q(1+rho)) ~ 44) ==")
    show("imm_sub", 1, mp.mpf("0.03"), "lin", p, mp.mpf(0), [48, 72, 96, 120])

    print("\n== (2) sublinear k=sqrt(X), b=1, rho=0.5 (predicted level x* ~ 125) ==")
    show("sqrt", 1, mp.mpf("0.5"), "sqrt", p, mp.mpf(0), [48, 96, 144])

    print("\n== (3) critical linear with immigration b=1 (rho = rho_c) ==")
    show("imm_crit", 1, rho_c, "lin", p, mp.mpf(0), [48, 64, 80, 96])

    print("\n== (4) critical linear, no immigration b=0: linear growth in n? ==")
    show("lin_crit", 0, rho_c, "lin", p, mp.mpf(0), [48, 96, 144])

    print("\n== (5) supercritical linear, b=0: rate r(rho) (universal bound ln(1/p) = 2.9957) ==")
    for rho in ("0.1", "0.3", "1.0"):
        show(f"sup rho={rho}", 0, mp.mpf(rho), "lin", p, mp.mpf(0), [24, 36, 48, 60])

    print("\n== (6) common-cause cap: s=0.01, supercritical rho=0.1, b=1 (bound E <= 1/s = 100) ==")
    show("cc", 1, mp.mpf("0.1"), "lin", p, mp.mpf("0.01"), [24, 48, 72])


if __name__ == "__main__":
    main()
