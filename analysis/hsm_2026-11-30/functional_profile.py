"""Dimension vs functional potential, and noisy effective rank (02.12.2026).

Part 1 (exact): for several parameter sets, compare
  dim V (minimal predictive dimension) with
  F_max(T) = max over words of length T of expected cumulative reward from e_{G,0} (exact Fraction),
  F_min(T) = min over words of length T,
  F_0(T)   = reward of the all-zero word (no diagnosis) — a fixed-protocol profile.
Part 2 (float, numpy): singular values of the truncated Hankel matrix under additive noise,
  effective rank at relative thresholds.

Run:  python functional_profile.py
"""

import itertools
from fractions import Fraction as F

import numpy as np

from hankel_exact import idx, matrix, observable_dim, PARAMS


def reward_of_word(K, full, P, word, T=None):
    n = 3 * (K + 1)
    M = {0: matrix(K, full, P, 0), 1: matrix(K, full, P, 1)}
    x = [F(0)] * n
    x[idx(0, 0)] = F(1)
    total = F(0)
    for a in word:
        x = [sum((M[a][i][j] * x[j] for j in range(n) if x[j] != 0), F(0)) for i in range(n)]
        total += sum(x[idx(k, 0)] for k in range(K + 1))
    return total


def profile(K, full, P, T):
    rewards = [reward_of_word(K, full, P, w) for w in itertools.product((0, 1), repeat=T)]
    return max(rewards), min(rewards), reward_of_word(K, full, P, (0,) * T)


def part1():
    cases = {
        "generic (r1=1/2,r2=1/3)": (F(1, 5), F(1, 10), F(3, 10), F(1, 2), F(1, 3)),
        "r1=r2 (1/2,1/2)": (F(1, 5), F(1, 10), F(3, 10), F(1, 2), F(1, 2)),
        "r2=0 (1/2,0)": (F(1, 5), F(1, 10), F(3, 10), F(1, 2), F(0)),
        "r1=0 (0,1/3)": (F(1, 5), F(1, 10), F(3, 10), F(0), F(1, 3)),
    }
    T = 6
    for K in (2, 3):
        print(f"== K={K}, T={T}, full repair ==")
        for name, P in cases.items():
            dimV = observable_dim(K, True, P)[0]
            fmax, fmin, f0 = profile(K, True, P, T)
            print(
                f"  {name:26s} dimV={dimV:2d}  Fmax={float(fmax):.4f}  Fmin={float(fmin):.4f}  F0={float(f0):.4f}"
            )


def part2(seed=0):
    rng = np.random.default_rng(seed)
    print("== noisy Hankel (float), K=2, L=4, full repair ==")
    import hankel_exact as he

    names = {
        "generic": PARAMS["alt1"],
        "r1=r2": (F(1, 5), F(1, 10), F(3, 10), F(1, 2), F(1, 2)),
        "r2=0": (F(1, 5), F(1, 10), F(3, 10), F(1, 2), F(0)),
    }
    L = 4
    for name, P in names.items():
        K = 2
        n = 3 * (K + 1)
        words = [w for length in range(L + 1) for w in itertools.product((0, 1), repeat=length)]
        M = {
            a: np.array([[float(x) for x in row] for row in matrix(K, True, P, a)]) for a in (0, 1)
        }
        c = np.zeros(n)
        for k in range(K + 1):
            c[idx(k, 0)] = 1.0
        x0 = np.zeros(n)
        x0[idx(0, 0)] = 1.0
        pasts = []
        for w in words:
            x = x0.copy()
            for a in w:
                x = M[a] @ x
            pasts.append(x)
        futures = [w for w in words if len(w) >= 1]
        H = np.zeros((len(pasts), len(futures)))
        for i, x in enumerate(pasts):
            for j, w in enumerate(futures):
                y = x.copy()
                tot = 0.0
                for a in w:
                    y = M[a] @ y
                    tot += c @ y
                H[i, j] = tot
        for sigma in (0.0, 1e-8, 1e-5, 1e-3):
            Hn = H + sigma * rng.standard_normal(H.shape)
            s = np.linalg.svd(Hn, compute_uv=False)
            s = s / s[0]
            eff = {thr: int(np.sum(s > thr)) for thr in (1e-6, 1e-3, 1e-2)}
            print(
                f"  {name:8s} sigma={sigma:7.0e} top singular values (rel): {np.round(s[:6], 6).tolist()}  effective rank @1e-6/1e-3/1e-2: {eff[1e-6]}/{eff[1e-3]}/{eff[1e-2]}"
            )


if __name__ == "__main__":
    part1()
    print()
    part2()
