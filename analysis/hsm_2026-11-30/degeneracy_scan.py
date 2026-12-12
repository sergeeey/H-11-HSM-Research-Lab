"""Parameter scan of the exact observable dimension (02.12.2026).

Question: is the value 2K+1 (full repair) a generic law, or a degeneracy of the chosen parameters?
Tests whether the full-repair dimension depends on the coincidence e0 == d0 + eta (= d_1),
and whether the partial-repair dimension is parameter-independent.

Run:  python degeneracy_scan.py
"""

import random
from fractions import Fraction as F

from hankel_exact import observable_dim


def run(P, Ks=(1, 2, 3, 4)):
    full = [observable_dim(K, True, P)[0] for K in Ks]
    part = [observable_dim(K, False, P)[0] for K in Ks]
    return full, part


def fmt(P):
    d0, eta, e0, r1, r2 = P
    return (
        f"d0={d0} eta={eta} e0={e0} r1={r1} r2={r2} | d1=d0+eta={d0 + eta} e0==d1:{e0 == d0 + eta}"
    )


if __name__ == "__main__":
    print("== structured: vary e0 with d0, eta, r1, r2 fixed (base d0=1/5, eta=1/10) ==")
    base_d0, base_eta, r1, r2 = F(1, 5), F(1, 10), F(4, 5), F(4, 5)
    for e0 in [F(1, 10), F(1, 5), F(3, 10), F(2, 5), F(1, 2), F(7, 10)]:
        P = (base_d0, base_eta, e0, r1, r2)
        full, part = run(P)
        print(
            f"e0={str(e0):>5} (e0==d1: {e0 == base_d0 + base_eta})  full dimV={full}  partial dimV={part}"
        )

    print()
    print("== random rational parameter sets (denominators <= 20), K=1..4 ==")
    rng = random.Random(20261202)
    counts = {}
    for trial in range(40):
        d0 = F(rng.randint(1, 9), rng.randint(10, 20))
        eta = F(rng.randint(1, 9), rng.randint(10, 20))
        e0 = F(rng.randint(1, 9), rng.randint(10, 20))
        r1 = F(rng.randint(1, 9), rng.randint(10, 20))
        r2 = F(rng.randint(1, 9), rng.randint(10, 20))
        P = (d0, eta, e0, r1, r2)
        full, part = run(P)
        coincide = e0 == d0 + eta
        key = (tuple(full), tuple(part), coincide)
        counts[key] = counts.get(key, 0) + 1
    for (full, part, coincide), c in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"count={c:2d}  full={list(full)}  partial={list(part)}  e0==d0+eta: {coincide}")
