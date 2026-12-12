"""Two competing traps with a slow exchange (01.12.2026): is the power law p*(T) ~ T^(-1/rho) preserved?

States: 0 = G, 1 = A, 2 = B (traps). Diagnosis-independent natural edges: G->A (n), G->B (n).
Diagnosis-only: damage G->A (d), G->B (d); repairs A->G (r), B->G (r), and exchange A->B (r), B->A (r).
Tree exponents: e_G = 2, e_A = e_B = 1, so rho = e_G - min e = 1 (naive prediction: p* ~ T^-1).
The exchange A<->B has rate p, so the mixing time between the traps is ~1/p, comparable with T at p* ~ 1/T.
Variant 'fast exchange': A<->B by natural edges (no p), which should restore the simple power law with rho = 1.
"""

import numpy as np

import traps_random as R

n = 3
slow = [
    (0, 1, "n"),
    (0, 2, "n"),
    (0, 1, "d"),
    (0, 2, "d"),
    (1, 0, "r"),
    (2, 0, "r"),
    (1, 2, "r"),
    (2, 1, "r"),
]
fast = [
    (0, 1, "n"),
    (0, 2, "n"),
    (0, 1, "d"),
    (0, 2, "d"),
    (1, 0, "r"),
    (2, 0, "r"),
    (1, 2, "n"),
    (2, 1, "n"),
]


def run(name, edges):
    rho = R.rho_of(n, edges)
    Ts = [200, 800, 3200, 12800]
    ps = []
    for T in Ts:
        ps.append(R.threshold(n, edges, T))
    print(f"{name}: rho={rho}, p*(T) = {[None if p is None else round(p, 6) for p in ps]}")
    if all(p is not None for p in ps):
        x = np.log(np.array(Ts, float))
        y = np.log(np.array(ps))
        loc = -(y[1:] - y[:-1]) / (x[1:] - x[:-1])
        print(
            f"   local exponents of p*(T): {[round(float(l), 4) for l in loc]}; predicted 1/rho = {1.0 / rho:.3f}"
        )
        print(f"   T*p*(T) = {[round(T * p, 4) for T, p in zip(Ts, ps)]}")


run("slow exchange (repair)", slow)
run("fast exchange (natural)", fast)
