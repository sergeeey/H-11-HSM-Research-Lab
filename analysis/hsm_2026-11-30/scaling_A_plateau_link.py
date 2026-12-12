"""Plateau vs Euler product P0 (03.12.2026). Protocol: PROTOCOL_scaling_2026-12-03.md, sections 1-3.

Model: uncapped count chain X' ~ Bin(X + b, q), q = 1 - p, death = absorption at 0.

Checks:
  (a) Kac: return time to 0 of the NON-absorbing chain, m0 = 1 + sum_x P(0,x) h_x, must equal 1/P0,
      where h_x = expected absorption time from x (same linear system as the lifetime).
  (b) Lifetime h_x vs P0: ratio R_b = h_x * P0 at the quasi-stationary level.
  (c) Slope d h_x / d ln x for large x (prediction P3: -> 1/(-ln q)).
  (d) Small-p asymptotics of ln(1/P0(1)) against pi^2/(6p) (prediction P5).

Run: put this file's directory as cwd and run `python scaling_A_plateau_link.py`
"""

import mpmath as mp

mp.mp.dps = 100


def P0(b, p):
    """[prod_{j>=1} (1 - q^j)]^b  (truncated where q^j < 10^-(dps))."""
    p = mp.mpf(p)
    q = 1 - p
    prod = mp.mpf(1)
    qj = mp.mpf(1)
    while True:
        qj *= q
        if qj < mp.mpf(10) ** (-mp.mp.dps - 5):
            break
        prod *= 1 - qj
    return prod**b


def binom_pmf(m, y, q, p):
    if y < 0 or y > m:
        return mp.mpf(0)
    return mp.binomial(m, y) * q**y * p ** (m - y)


def absorb_times(b, p, K):
    """h[i] = E_{i+1}[T], T = hitting time of 0, chain X' ~ Bin(X+b, q) on states 1..K.

    Mass that jumps above K is dropped (truncation; checked by varying K)."""
    p = mp.mpf(p)
    q = 1 - p
    A = mp.matrix(K, K)
    for x in range(1, K + 1):
        i = x - 1
        A[i, i] = 1
        m = x + b
        for y in range(1, K + 1):
            A[i, y - 1] -= binom_pmf(m, y, q, p)
    rhs = mp.matrix([1] * K)
    return mp.lu_solve(A, rhs)


def main():
    p = mp.mpf("0.05")
    q = 1 - p
    Lq = -mp.log(q)
    print(f"p={p}, -ln q={mp.nstr(Lq, 10)}, 1/(-ln q)={mp.nstr(1 / Lq, 10)}")

    results = {}
    for b in (1, 2, 3):
        K = int(2 * b * q / p) + 60
        h = absorb_times(b, p, K)
        P0b = P0(b, p)
        # (a) Kac check: return time of non-absorbing chain from 0
        m0 = mp.mpf(1)
        for x in range(1, K + 1):
            m0 += binom_pmf(b, x, q, p) * h[x - 1]
        kac_rel = abs(m0 * P0b - 1)
        print(f"\n== b={b}, K={K} ==")
        print(f"  P0            = {mp.nstr(P0b, 12)}")
        print(f"  1/P0          = {mp.nstr(1 / P0b, 12)}")
        print(f"  m0 (return)   = {mp.nstr(m0, 12)}   |m0*P0-1| = {mp.nstr(kac_rel, 3)}")
        # (b) lifetime at several starts
        xs = [1, max(1, int(b * q / p)), K // 2]
        for x in xs:
            print(
                f"  h_{x:<4d}        = {mp.nstr(h[x - 1], 12)}   h*P0 = {mp.nstr(h[x - 1] * P0b, 8)}"
            )
        results[b] = (h, P0b)
        # truncation check on the quasi-stationary level
        h2 = absorb_times(b, p, K + 40)
        xq = max(1, int(b * q / p))
        print(
            f"  truncation: h_{xq} (K)={mp.nstr(h[xq - 1], 12)}  (K+40)={mp.nstr(h2[xq - 1], 12)}"
        )

    print("\n== ratio R_b = h_{bq/p} * P0(b) and growth ==")
    prev = None
    for b in (1, 2, 3):
        h, P0b = results[b]
        xq = max(1, int(b * q / p))
        R = h[xq - 1] * P0b
        grow = "" if prev is None else f"   R_b/R_(b-1) = {mp.nstr(R / prev, 8)}"
        print(f"  b={b}: R_b = {mp.nstr(R, 10)}{grow}")
        prev = R

    print("\n== slope of h_x in ln x (prediction P3: 1/(-ln q)) for b=1 ==")
    h, _ = results[1]
    for x1, x2 in ((10, 20), (20, 40), (40, 80)):
        s = (h[x2 - 1] - h[x1 - 1]) / mp.log(mp.mpf(x2) / x1)
        print(f"  x: {x1} -> {x2}: slope = {mp.nstr(s, 8)}")
    print(f"  predicted limit 1/(-ln q) = {mp.nstr(1 / Lq, 8)}")

    print("\n== small-p asymptotics of ln(1/P0(1)) (prediction P5: ~ pi^2/(6p)) ==")
    for pp in ("0.05", "0.02", "0.01", "0.005"):
        pv = mp.mpf(pp)
        lnP = mp.log(P0(1, pv))
        print(
            f"  p={pp}: ln(1/P0) = {mp.nstr(-lnP, 8)}   pi^2/(6p) = {mp.nstr(mp.pi**2 / (6 * pv), 8)}"
            f"   ratio = {mp.nstr(-lnP / (mp.pi**2 / (6 * pv)), 6)}"
        )


if __name__ == "__main__":
    main()
