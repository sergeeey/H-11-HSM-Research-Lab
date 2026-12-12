"""Asymmetric two-trap graph with slow exchange (01.12.2026).

States: 0=G, 1=A (trap, direct repair A->G), 2=B (trap), 3=C (repair path B->C->G).
Natural G->A, G->B. Diagnosis damage G->A, G->B (diagnosis-only).
Repairs: A->G (r), B->C (r), C->G (r); exchange A->B and B->A: slow (r) or fast (natural 'n').
The asymmetry (B needs two repairs, A needs one) breaks lumpability of {A,B}, so the exchange may matter.
Compares the threshold p*(T) for slow and fast exchange and the local exponents against 1/rho.
"""

import numpy as np

import traps_random as R

n = 4
base = [(0, 1, "n"), (0, 2, "n"), (0, 1, "d"), (0, 2, "d"), (1, 0, "r"), (2, 3, "r"), (3, 0, "r")]
slow = base + [(1, 2, "r"), (2, 1, "r")]
fast = base + [(1, 2, "n"), (2, 1, "n")]


def run(name, edges):
    rho = R.rho_of(n, edges)
    Ts = [200, 800, 3200, 12800]
    ps = [R.threshold(n, edges, T) for T in Ts]
    print(f"{name}: rho={rho}; p*(T) = {[None if p is None else round(p, 6) for p in ps]}")
    if rho and all(p is not None for p in ps):
        x = np.log(np.array(Ts, float))
        y = np.log(np.array(ps))
        loc = -(y[1:] - y[:-1]) / (x[1:] - x[:-1])
        print(f"   local exponents: {[round(float(l), 4) for l in loc]}; 1/rho = {1.0 / rho:.4f}")
        print(f"   T*p*^rho(T) = {[round(T * p**rho, 5) for T, p in zip(Ts, ps)]}")


run("asymmetric, slow exchange", slow)
run("asymmetric, fast exchange", fast)
