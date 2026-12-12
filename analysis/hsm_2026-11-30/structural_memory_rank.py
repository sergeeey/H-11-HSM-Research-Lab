"""Minimal linear dimension of the functional state under full vs partial repair (02.12.2026).
Controlled model: state (k, h), k = wear level in {0..K}, h in {G=0, D1=1, D2=2}.
Action a in {0,1} (diagnosis) applied before natural step:
  a=1: k <- min(k+1, K); diagnosis repairs D1 -> G with prob r1.
       full repair:    D2 -> G with prob r2 (deep state reset: the whole damage is cleared)
       partial repair: D2 -> D1 with prob r2 (deep damage is only partly cleared; occupancy carries over)
  natural: G -> D1 with prob d_k = d0 + eta*k; D1 -> D2 with prob e0; D2 stays.
Reward r(h) = 1 if h = G, counted after each step.
Minimal linear representation of the action-to-reward map: the rank of the matrix whose rows are the state
distributions mu_u (from the initial state) over all action words u of length <= L (reachable set spans the state space
of any linear predictor; the Hankel rank equals this spanning dimension).
Output: rank for full and partial repair as a function of K.
"""

import itertools

import numpy as np

d0, eta, e0, r1, r2 = 0.2, 0.1, 0.3, 0.8, 0.8


def index(k, h, K):
    return k * 3 + h


def step(mu, a, K, full):
    n = 3 * (K + 1)
    new = np.zeros(n)
    for k in range(K + 1):
        for h in range(3):
            p = mu[index(k, h, K)]
            if p == 0.0:
                continue
            k1, h1 = k, h
            branches = [(k1, h1, 1.0)]
            if a == 1:
                k1 = min(k + 1, K)
                if h == 1:
                    branches = [(k1, 0, r1), (k1, 1, 1 - r1)]
                elif h == 2:
                    if full:
                        branches = [(k1, 0, r2), (k1, 2, 1 - r2)]
                    else:
                        branches = [(k1, 1, r2), (k1, 2, 1 - r2)]
                else:
                    branches = [(k1, 0, 1.0)]
            for kb, hb, pb in branches:
                # natural step
                if hb == 0:
                    dk = d0 + eta * kb
                    outs = [(kb, 1, dk), (kb, 0, 1 - dk)]
                elif hb == 1:
                    outs = [(kb, 2, e0), (kb, 1, 1 - e0)]
                else:
                    outs = [(kb, 2, 1.0)]
                for kc, hc, pc in outs:
                    new[index(kc, hc, K)] += p * pb * pc
    return new


def reachable_rank(K, full, L=4):
    n = 3 * (K + 1)
    mu0 = np.zeros(n)
    mu0[index(0, 0, K)] = 1.0
    vecs = []
    for length in range(L + 1):
        for word in itertools.product((0, 1), repeat=length):
            mu = mu0.copy()
            for a in word:
                mu = step(mu, a, K, full)
            vecs.append(mu)
    M = np.array(vecs)
    return int(np.linalg.matrix_rank(M, tol=1e-10)), M.shape


for K in (1, 2, 3):
    rf, shf = reachable_rank(K, True)
    rp, shp = reachable_rank(K, False)
    print(
        f"K={K}: rank full repair = {rf} (words {shf[0]}), rank partial repair = {rp} (words {shp[0]})"
    )
