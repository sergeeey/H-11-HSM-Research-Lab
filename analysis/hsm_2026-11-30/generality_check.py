"""Generality of the golden-ratio threshold and asymptotics (02.12.2026).

  G1. Discrete-time 3-state chain with per-step probabilities h*rate: threshold e/S -> phi as h -> 0?
  G2. Continuous 4-state chain G->D1->D2->D3, repairs r1,r2,r3 with sum S (e1=e2=e):
      threshold at which the optimal allocation hits the corner r3 = S. Is it golden?
  G3. Relaxation band of the 3-state continuous chain: argmax of the decay rate.
  G4. Decay with r2 = 0: P_G(t) versus the predicted rate gamma0 = b/2 - sqrt(b^2/4 - d e),
      b = d + S + e.

Run:  python generality_check.py
"""

import numpy as np

from continuous_check import PHI, stationary, grid_argmax, discrete_piG


def chain_generator(d, es, rs):
    """States: G, D1..Dm. Entries: G->D1 (d); Di->D(i+1) (es[i-1]); Di->G (rs[i-1]); D_m stays."""
    m = len(rs)
    n = m + 1
    Q = np.zeros((n, n))
    Q[0, 1] = d
    for i in range(1, m + 1):
        if i < m:
            Q[i, i + 1] = es[i - 1]
        Q[i, 0] = rs[i - 1]
        Q[i, i] = -(rs[i - 1] + (es[i - 1] if i < m else 0.0))
    Q[0, 0] = -d
    return Q


def piG_chain(d, es, rs):
    return stationary(chain_generator(d, es, rs))[0]


def best_allocation_m2(d, e, S, n=60):
    """Grid over the simplex r1+r2+r3 = S for the 4-state chain (e1 = e2 = e)."""
    best = (-1.0, None)
    grid = np.linspace(0, S, n + 1)
    for r1 in grid:
        for r2 in grid:
            r3 = S - r1 - r2
            if r3 < -1e-12:
                continue
            r3 = max(r3, 0.0)
            val = piG_chain(d, [e, e], [r1, r2, r3])
            if val > best[0]:
                best = (val, (r1, r2, r3))
    return best


def threshold_bisect(fn, lo, hi, iters=40):
    """Find smallest e where fn(e) is True (corner reached), assuming monotone."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if fn(mid):
            hi = mid
        else:
            lo = mid
    return hi


if __name__ == "__main__":
    print("== G1. discrete-time 3-state chain, probabilities = h * rates; threshold e/S ==")
    d_rate, S = 0.3, 1.0
    for h in (0.2, 0.1, 0.05, 0.02):
        dh, Sh = d_rate * h, S * h

        def corner(eh, dh=dh, Sh=Sh):
            if eh + Sh > 1:
                return False
            arg, _ = grid_argmax(lambda x: discrete_piG(dh, eh, Sh - x, x), Sh, n=801)
            return abs(arg - Sh) < 1e-3 * Sh

        hi = threshold_bisect(corner, 0.05 * Sh, 1.0 - Sh, iters=35)
        print(f"   h={h:5.2f}: threshold e/S = {hi / Sh:.5f}  (golden ratio {PHI:.5f})")

    print("\n== G2. continuous 4-state chain G->D1->D2->D3: threshold for corner r3 = S ==")
    S = 1.0
    for d in (0.3, 1.0):

        def corner4(e):
            val, arg = best_allocation_m2(d, e, S, n=40)
            return arg is not None and arg[2] > S - 1e-9

        lo, hi = 0.2, 6.0
        if not corner4(hi):
            print(f"   d={d}: corner not reached up to e={hi}")
            continue
        t = threshold_bisect(corner4, lo, hi, iters=14)
        print(f"   d={d}: threshold e/S = {t:.4f}  (3-state golden ratio {PHI:.4f})")

    print("\n== G3. relaxation band (3-state, continuous): argmax of decay rate ==")
    from continuous_check import relaxation_rate

    for d, e in [(0.3, 1.0), (0.2, 0.2), (1.5, 1.0)]:
        arg, _ = grid_argmax(lambda x: relaxation_rate(d, e, S, x), S, n=2001)
        b = d + S + e
        band = (b / 2 - np.sqrt(d * e), b / 2 + np.sqrt(d * e))
        print(
            f"   d={d} e={e}: argmax gamma r2={arg:.4f}; predicted band "
            f"[{max(0, band[0]):.4f}, {min(S, band[1]):.4f}] with max rate b/2={b / 2:.4f}"
        )

    print("\n== G4. decay with r2 = 0: P_G(t) vs predicted gamma0 ==")
    d, e, S = 0.3, 1.0, 1.0
    b = d + S + e
    gamma0 = b / 2 - np.sqrt(b * b / 4 - d * e)
    Q = np.array([[-d, d, 0.0], [S, -(S + e), e], [0.0, 0.0, 0.0]])
    evals, evecs = np.linalg.eig(Q)
    inv = np.linalg.inv(evecs)
    x0 = np.array([1.0, 0.0, 0.0])
    ts = [2.0, 4.0, 6.0, 8.0]
    pG = []
    for t in ts:
        pt = evecs @ np.diag(np.exp(evals * t)) @ inv @ x0
        pG.append(pt[0].real)
    rates = [-np.log(pG[i + 1] / pG[i]) / (ts[i + 1] - ts[i]) for i in range(len(ts) - 1)]
    print(
        f"   predicted gamma0 = {gamma0:.6f}; measured decay rates of P_G: {[round(r, 6) for r in rates]}"
    )
