"""Three-state extension of the diagnostic-threshold model (01.12.2026).

States: G (good, reward 1), D1 (mildly damaged), D2 (severely damaged). Start G.
Natural degradation per step (both policies): G -> D1 w.p. d1, D1 -> D2 w.p. d2.
Diagnosis (always-policy only, applied after natural degradation):
  G  -> D1 w.p. q         (damage caused by the measurement)
  D1 -> G  w.p. p         (repair, p = a*r)
  D2 -> D1 w.p. p         (partial repair of severe damage)
Never-policy: natural degradation only.
F(T;p) = sum_{t=1..T} [P_always(G at t) - P_never(G at t)].

Checks: (i) uniqueness and monotonicity of F in p on (0,1]; (ii) behaviour of p*(T) for T up to 200;
(iii) asymptotic T*p*(T) and comparison with the two-state constant q(1-d1)/d1.
"""

import numpy as np

STATES = ["G", "D1", "D2"]


def transition(p, d1, d2, q, diagnose):
    """Row-stochastic matrix: P[i, j] = P(next=j | now=i)."""
    P = np.zeros((3, 3))
    # natural degradation first
    N = np.zeros((3, 3))
    N[0, 0], N[0, 1] = 1 - d1, d1
    N[1, 1], N[1, 2] = 1 - d2, d2
    N[2, 2] = 1.0
    if not diagnose:
        return N
    # diagnosis acts on the post-degradation state
    Dg = np.zeros((3, 3))
    Dg[0, 0], Dg[0, 1] = 1 - q, q
    Dg[1, 0], Dg[1, 1] = p, 1 - p
    Dg[2, 1], Dg[2, 2] = p, 1 - p
    return N @ Dg


def F(T, p, d1, d2, q):
    Pa = transition(p, d1, d2, q, True)
    Pn = transition(p, d1, d2, q, False)
    va = np.array([1.0, 0.0, 0.0])
    vn = va.copy()
    tot = 0.0
    for _ in range(T):
        va = va @ Pa
        vn = vn @ Pn
        tot += va[0] - vn[0]
    return tot


def threshold(T, d1, d2, q):
    lo, hi = 1e-12, 1.0
    flo, fhi = F(T, lo, d1, d2, q), F(T, hi, d1, d2, q)
    if (flo > 0) == (fhi > 0):
        return None
    for _ in range(120):
        mid = (lo + hi) / 2
        fm = F(T, mid, d1, d2, q)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2


if __name__ == "__main__":
    print("(i) uniqueness/monotonicity in p on a grid (T = 1..25)")
    bad_m, bad_u = 0, 0
    cells = 0
    for T in range(1, 26):
        for d1 in (0.02, 0.1, 0.3):
            for d2 in (0.02, 0.2):
                for q in (0.05, 0.2, 0.5):
                    cells += 1
                    xs = np.linspace(1e-6, 1, 400)
                    vals = np.array([F(T, x, d1, d2, q) for x in xs])
                    if np.any(np.diff(vals) < -1e-10):
                        bad_m += 1
                    ch = np.sum((vals[1:] > 0) != (vals[:-1] > 0))
                    if ch > 1:
                        bad_u += 1
    print(f"   cells {cells}; non-monotone: {bad_m}; more than one sign change: {bad_u}")

    print("(ii) p*(T) and asymptotics for d1=0.1, d2=0.2, q=0.2")
    d1, d2, q = 0.1, 0.2, 0.2
    seq = []
    for T in (1, 2, 5, 10, 25, 50, 100, 200):
        s = threshold(T, d1, d2, q)
        seq.append((T, None if s is None else round(s, 6), None if s is None else round(T * s, 5)))
    print("   (T, p*, T*p*):", seq)
    C2 = q * (1 - d1) / d1
    print(f"   two-state constant q(1-d1)/d1 = {C2:.5f} (for comparison)")

    print("(iii) p*(T) monotone in T (T = 1..120)?")
    s120 = [threshold(T, d1, d2, q) for T in range(1, 121)]
    s120 = [s for s in s120 if s is not None]
    mono = all(s120[i + 1] <= s120[i] + 1e-12 for i in range(len(s120) - 1))
    print(f"   nonincreasing: {mono}; length {len(s120)}")
