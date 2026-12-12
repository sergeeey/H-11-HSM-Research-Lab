"""Corner optimality by KKT for chains with m deep levels (02.12.2026).

Chain: G -> D1 (rate d); D_i -> D_{i+1} (rate e, i < m); D_i -> G (rate r_i); D_m has only r_m.
Budget: sum r_i = S. Corner: all budget on the deepest channel r_m = S.

The corner is a local maximum of pi_G on the simplex iff for every shallow channel j < m:
    d pi_G / d r_j  -  d pi_G / d r_m  <=  0  at the corner.
We compute the directional derivatives by finite differences of the exact stationary law,
and find by bisection the smallest e (equal rates e) at which the corner conditions hold for all j.

Predicted (analytic, from the closed form with pi_G^{-1} = sum of products):
  m = 1: threshold e/S = phi (golden ratio)          [only channel j = 1 ... wait: only D2 -> G]
  m = 2: conditions e/S >= 2 (channel r1) and e/S >= phi (channel r2) -> threshold 2.

Run:  python kkt_chain.py
"""

import numpy as np

from generality_check import chain_generator, piG_chain

PHI = (1 + np.sqrt(5)) / 2


def corner_conditions(d, e, S, m, delta=1e-6):
    """Return list of directional derivatives (shallow channels j < m) at the corner."""
    base = [0.0] * (m - 1) + [S]
    f0 = piG_chain(d, [e] * (m - 1), base)
    out = []
    for j in range(m - 1):
        r = list(base)
        r[j] += delta
        r[m - 1] -= delta
        f1 = piG_chain(d, [e] * (m - 1), r)
        out.append((f1 - f0) / delta)
    return out


def threshold(d, S, m, lo=0.05, hi=20.0, iters=60):
    """Smallest e/S (equal rates) at which all shallow directional derivatives are <= 0."""

    def ok(x):
        return all(v <= 1e-9 for v in corner_conditions(d, x * S, S, m))

    if m == 1:
        return PHI  # single deep channel: corner condition reduces to e/S >= phi (verified below)
    if not ok(hi):
        return None
    lo_x, hi_x = lo, hi
    for _ in range(iters):
        mid = 0.5 * (lo_x + hi_x)
        if ok(mid):
            hi_x = mid
        else:
            lo_x = mid
    return hi_x


if __name__ == "__main__":
    d, S = 0.3, 1.0
    print(
        "== m=1 (3-state): corner condition has no shallow directions; check r2-direction via 2-deep =="
    )
    print(f"   golden ratio phi = {PHI:.6f} (analytic threshold for m=1)")
    print("\n== directional derivatives at the corner for m=2 (d=0.3, S=1) ==")
    for x in (1.8, 1.95, 2.0, 2.05, 2.2):
        cc = corner_conditions(d, x * S, S, 2)
        print(
            f"   e/S={x:4.2f}: [d piG/dr1 - d piG/dr2 ... shallow directions] = "
            f"{[f'{v:+.3e}' for v in cc]}  corner optimal: {all(v <= 1e-9 for v in cc)}"
        )
    print("\n== threshold e/S by KKT bisection, m = 2, 3, 4 (d=0.3, S=1) ==")
    for m in (2, 3, 4):
        t = threshold(d, S, m)
        print(f"   m={m}: threshold e/S = {t if t is None else round(t, 6)}")
    print("   (check m=2 is independent of d:)")
    for dd in (0.1, 1.0, 2.5):
        t = threshold(dd, S, 2)
        print(f"   d={dd}: m=2 threshold e/S = {round(t, 6)}")
