"""Critical linear repair with immigration: power-law exponent at larger n (03.12.2026).

scaling_E showed local exponents kappa_n = d lnE / d ln n still drifting up at n <= 80:
  p=0.05, b=1: 19.11, 19.39, 19.53   (1/(-ln q) = 19.50; 1/p = 20)
  p=0.10, b=1:  9.62,  9.71,  9.76   (1/(-ln q) =  9.49; 1/p = 10)
  p=0.05, b=2: 36.31, 37.65, 38.29   (2/p = 40)
This script extends n to 192 to see the limit. Candidates: b/p, b/(-ln q), other.
Run: `python scaling_F_critical_exponent.py`
"""

import mpmath as mp

from scaling_C_regimes import build_P
from scaling_E_checks import lifetime_from_P

mp.mp.dps = 70


def main():
    for pv, b in (("0.05", 1), ("0.10", 1)):
        p = mp.mpf(pv)
        q = 1 - p
        ns = [96, 128, 160, 192]
        prev_e = None
        prev_n = None
        print(f"\n== p={pv}, b={b}: local exponent kappa between consecutive n ==", flush=True)
        print(
            f"   candidates: b/p={mp.nstr(b / p, 6)}, b/(-ln q)={mp.nstr(b / (-mp.log(q)), 6)}",
            flush=True,
        )
        for n in ns:
            P = build_P(n, b, p / q, "lin", p)
            e = lifetime_from_P(P, n)
            if prev_e is not None:
                k = (mp.log(e) - mp.log(prev_e)) / (mp.log(n) - mp.log(prev_n))
                print(
                    f"   n={n}: E={mp.nstr(e, 8)}  kappa({prev_n}->{n})={mp.nstr(k, 6)}", flush=True
                )
            else:
                print(f"   n={n}: E={mp.nstr(e, 8)}", flush=True)
            prev_e, prev_n = e, n


if __name__ == "__main__":
    main()
