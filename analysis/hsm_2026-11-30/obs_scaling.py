import numpy as np
import observability_check as O
res = {}
for p in (0.02, 0.01, 0.005, 0.0025):
    best = None
    for t in np.unique(np.round(np.logspace(0, np.log10(20/p), 200)).astype(int)):
        g1 = np.linalg.matrix_power(O.P(p), t)[0, 0]
        g2 = np.linalg.matrix_power(O.P(p, 2.0, 2.0), t)[0, 0]
        D = g2 - g1
        if abs(D) < 1e-300: continue
        N = 4 * g1 * (1 - g1) / D**2
        if best is None or N < best[1]:
            best = (t, N)
    res[p] = best
    print(f'p={p}: optimal t={best[0]} (1/p={1/p:.0f}, t*p={best[0]*p:.3f}), N_min={best[1]:.4e}, N_min*p={best[1]*p:.4e}')
