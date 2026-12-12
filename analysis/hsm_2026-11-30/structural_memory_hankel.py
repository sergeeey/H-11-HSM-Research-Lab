"""Hankel rank of the reward prediction map (02.12.2026).
H[u, v] = expected future reward accumulated during the action word v, starting from the distribution mu_u reached after the
past action word u. Rank(H) = minimal dimension of a linear predictor state for the reward (predictive-state / Hankel
realisation). Compare full vs partial repair, and vary K.
Model as in structural_memory_rank.py.
"""

import itertools

import numpy as np

from structural_memory_rank import index, step, d0, eta, e0, r1, r2  # noqa: F401  (reuse the same dynamics)


def future_reward(mu, word, K, full):
    total = 0.0
    m = mu.copy()
    for a in word:
        m = step(m, a, K, full)
        total += sum(m[index(k, 0, K)] for k in range(K + 1))
    return total


def hankel_rank(K, full, L=3):
    n = 3 * (K + 1)
    mu0 = np.zeros(n)
    mu0[index(0, 0, K)] = 1.0
    pasts = []
    for length in range(L + 1):
        for w in itertools.product((0, 1), repeat=length):
            m = mu0.copy()
            for a in w:
                m = step(m, a, K, full)
            pasts.append(m)
    futures = [w for length in range(L + 1) for w in itertools.product((0, 1), repeat=length)]
    H = np.zeros((len(pasts), len(futures)))
    for i, mu in enumerate(pasts):
        for j, w in enumerate(futures):
            H[i, j] = future_reward(mu, w, K, full)
    return int(np.linalg.matrix_rank(H, tol=1e-9)), H.shape


if __name__ == "__main__":
    for K in (1, 2, 3):
        rf, shf = hankel_rank(K, True)
        rp, shp = hankel_rank(K, False)
        print(f"K={K}: Hankel rank full repair = {rf}, partial repair = {rp} (matrix {shf})")
