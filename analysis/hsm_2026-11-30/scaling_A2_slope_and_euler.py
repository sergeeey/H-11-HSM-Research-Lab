"""Slope of lifetime in ln x (prediction P3) and exact Euler/Dedekind asymptotics of P0 (03.12.2026).

Uses scaling_A_plateau_link.absorb_times. Truncation K is chosen large enough for the largest x shown
(earlier run with K=98 was invalid for x >= 40: see ERROR_LOG E53).

Euler/Dedekind check: with x = -ln q, prod_{j>=1}(1 - e^{-jx}) = sqrt(2 pi / x) * exp(-pi^2/(6x) + x/24) * (1 + O(exp(-4 pi^2/x)))
so ln(1/P0(1)) = pi^2/(6x) - (1/2) ln(2 pi / x) - x/24 + O(exp(-4 pi^2/x)).
"""

import mpmath as mp

from scaling_A_plateau_link import P0, absorb_times

mp.mp.dps = 100


def main():
    p = mp.mpf("0.05")
    q = 1 - p
    x = -mp.log(q)
    pred = 1 / x
    b = 1
    K = 260
    h = absorb_times(b, p, K)
    print(f"K={K}, b=1, p=0.05, predicted slope 1/(-ln q) = {mp.nstr(pred, 10)}")
    pts = [10, 20, 40, 80, 120, 160]
    for i in range(len(pts) - 1):
        x1, x2 = pts[i], pts[i + 1]
        s = (h[x2 - 1] - h[x1 - 1]) / mp.log(mp.mpf(x2) / x1)
        print(f"  slope {x1}->{x2}: {mp.nstr(s, 8)}")
    print("  h_x - ln(x)/(-ln q) (should tend to a constant):")
    for xx in pts:
        c = h[xx - 1] - mp.log(xx) * pred
        print(f"    x={xx:4d}: h={mp.nstr(h[xx - 1], 12)}  intercept={mp.nstr(c, 12)}")

    print("\n== Euler/Dedekind check of ln(1/P0(1)) ==")
    for pp in ("0.05", "0.02", "0.01"):
        pv = mp.mpf(pp)
        xv = -mp.log(1 - pv)
        exact = -mp.log(P0(1, pv))
        approx = mp.pi**2 / (6 * xv) - mp.log(2 * mp.pi / xv) / 2 - xv / 24
        print(
            f"  p={pp}: exact={mp.nstr(exact, 12)}  eta-approx={mp.nstr(approx, 12)}  "
            f"diff={mp.nstr(exact - approx, 3)}  (protocol's pi^2/(6p) = {mp.nstr(mp.pi**2 / (6 * pv), 8)})"
        )


if __name__ == "__main__":
    main()
