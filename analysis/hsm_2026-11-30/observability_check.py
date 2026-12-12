"""Hidden-reserve observability for the family (02.12.2026).
g_k = P^k(G,G) (return probability at step k, from G).
(O1) check g1 = s; g2 = s^2 + (1-s) a p; g3 = s^3 + (1-s) a p [1 + 2s - (a+b) p] (a=alpha, b=beta).
(O2) rescaling (b, gD) -> lam (b, gD): exact pi unchanged; g3' - g3 = -(1-s) a b (lam-1) p^2; g1, g2 unchanged.
(O3) for a Bernoulli return indicator at step t with mean g_t: detection of the rescaling with 2-sigma
     needs N(t) ~ 4 g_t (1-g_t) / Delta_t^2, Delta_t = g_t(lam=2) - g_t(lam=1). Scan t to find the optimal
     horizon; compare with the reserve timescale 1/(beta p).
"""

import numpy as np

s, a, b, gD = 0.5, 0.25, 1.0, 1.0


def P(p, bb=None, gg=None):
    bb = b if bb is None else bb
    gg = gD if gg is None else gg
    return np.array(
        [[s, 1 - s, 0.0], [a * p, 1 - (a + bb) * p, bb * p], [0.0, gg * p * p, 1 - gg * p * p]]
    )


def gk(p, k, bb=None, gg=None):
    M = np.linalg.matrix_power(P(p, bb, gg), k)
    return M[0, 0]


# (O1)
for p in (0.05, 0.01):
    print(
        f"(O1) p={p}: g1={gk(p, 1):.12f} (s={s}); g2={gk(p, 2):.12f} vs {s * s + (1 - s) * a * p:.12f}; "
        f"g3={gk(p, 3):.12f} vs {s**3 + (1 - s) * a * p * (1 + 2 * s - (a + b) * p):.12f}"
    )

# (O2) rescaling
for p in (0.05, 0.01):
    lam = 2.0
    d3 = gk(p, 3, bb=lam * b, gg=lam * gD) - gk(p, 3)
    pred = -(1 - s) * a * b * (lam - 1) * p * p
    print(
        f"(O2) p={p}: g3 change={d3:.6e}, predicted {pred:.6e}; g1 change={gk(p, 1, lam * b, lam * gD) - gk(p, 1):.1e}; "
        f"g2 change={gk(p, 2, lam * b, lam * gD) - gk(p, 2):.1e}"
    )

# (O3) sample size vs horizon for p = 0.01 (reserve timescale 1/(beta p) = 100)
p = 0.01
rows = []
for t in (3, 10, 30, 60, 100, 150, 200, 300, 500, 800):
    g1t = np.linalg.matrix_power(P(p), t)[0, 0]
    g2t = np.linalg.matrix_power(P(p, b * 2, gD * 2), t)[0, 0]
    D = g2t - g1t
    N = 4 * g1t * (1 - g1t) / D**2 if abs(D) > 0 else float("inf")
    rows.append((t, round(g1t, 6), f"{D:.3e}", f"{N:.3e}"))
for r in rows:
    print("(O3) t=%d g=%s Delta=%s N_required=%s" % r)
