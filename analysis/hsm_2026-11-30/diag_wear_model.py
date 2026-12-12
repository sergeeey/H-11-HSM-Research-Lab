"""Minimal diagnosis-wear-repair model: exhaustive achievable sets (02.12.2026).

State (h, k): h in {G, D}; k in {0..K} = cumulative diagnostic wear.
Step t (t = 0..T-1), observed state (h, k) (perfect observation), decision u in {0,1}:
  u = 1 (diagnosis): k <- min(k+1, K) [irreversible wear]; if h = D, repaired to G with prob rho.
  u = 0: nothing.
  natural step: if h = G, G -> D with prob d_k = d0 + eta*k (wear raises future degradation); D stays D (no passive repair).
  reward: 1 if h_{t+1} = G.
Objectives (per policy): V = E[sum_t 1{h_{t+1}=G}] (functional reward), Res = E[K - k_T] (remaining diagnostic capacity).
Classes: NONE (u == 0 everywhere), FORCED (u = 1 at t = 0 in every state), OPTIONAL (all closed-loop policies).
Exhaustive over all 2^(T*2*(K+1)) deterministic closed-loop policies.
Questions: dominance of NONE points by FORCED points (does less diagnosis reach points forced diagnosis cannot?);
           whether the full optional set strictly contains the other two.
"""

import itertools

import numpy as np

T = 3
K = 2
d0, eta, rho = 0.2, 0.1, 0.8
STATES = [(h, k) for h in (0, 1) for k in range(K + 1)]  # h: 0=G, 1=D
KEYS = [(t, h, k) for t in range(T) for h in (0, 1) for k in range(K + 1)]
IDX = {key: i for i, key in enumerate(KEYS)}


def evaluate(policy_bits):
    """policy_bits: tuple of 0/1 for each key in KEYS. Returns (V, Res)."""
    dist = {(0, 0): 1.0}  # start G with wear 0
    V = 0.0
    for t in range(T):
        new = {}
        for (h, k), p in dist.items():
            u = policy_bits[IDX[(t, h, k)]]
            h1, k1 = h, k
            if u == 1:
                k1 = min(k + 1, K)
                if h == 1:
                    # repair with prob rho
                    for hh, pp in ((0, rho), (1, 1 - rho)):
                        q = p * pp
                        for hn, pn in _natural(hh, k1):
                            key = (hn, k1)
                            new[key] = new.get(key, 0.0) + q * pn
                    continue
            for hn, pn in _natural(h1, k1):
                key = (hn, k1)
                new[key] = new.get(key, 0.0) + p * pn
        dist = new
        V += sum(p for (h, k), p in dist.items() if h == 0)
    Res = sum(p * (K - k) for (h, k), p in dist.items())
    return V, Res


def _natural(h, k):
    if h == 0:
        d = d0 + eta * k
        return [(1, d), (0, 1 - d)]
    return [(1, 1.0)]


def pareto(points):
    """Return the set of non-dominated (weakly maximised) points."""
    pts = sorted(set(points), reverse=True)
    front = []
    best_res = -np.inf
    for v, r in pts:
        if r > best_res + 1e-12:
            front.append((v, r))
            best_res = r
    return front


def dominated_by(point, others):
    v, r = point
    return any(ov >= v - 1e-12 and orr >= r - 1e-12 and (ov, orr) != (v, r) for ov, orr in others)


if __name__ == "__main__":
    n = 2 ** len(KEYS)
    print(f"policies: {n} (keys={len(KEYS)})")
    allpts = {}
    none_bits = tuple(0 for _ in KEYS)
    forced_mask = [IDX[(0, h, k)] for h in (0, 1) for k in range(K + 1)]
    cls_none, cls_forced, cls_opt = [], [], []
    for bits in itertools.product((0, 1), repeat=len(KEYS)):
        V, Res = evaluate(bits)
        pt = (round(V, 12), round(Res, 12))
        cls_opt.append(pt)
        if all(bits[i] == 0 for i in range(len(KEYS))):
            cls_none.append(pt)
        if all(bits[i] == 1 for i in forced_mask):
            cls_forced.append(pt)
    print("NONE class points:", sorted(set(cls_none)))
    fr_f = pareto(cls_forced)
    fr_n = pareto(cls_none)
    fr_o = pareto(cls_opt)
    print("Pareto FORCED :", [(round(a, 6), round(b, 6)) for a, b in fr_f])
    print("Pareto NONE   :", [(round(a, 6), round(b, 6)) for a, b in fr_n])
    print("Pareto OPTIONAL:", [(round(a, 6), round(b, 6)) for a, b in fr_o])
    undom = [pt for pt in set(cls_none) if not dominated_by(pt, set(cls_forced))]
    print(
        "NONE points NOT weakly dominated by any FORCED point:",
        [(round(a, 6), round(b, 6)) for a, b in undom],
    )
    undom_opt_vs_forced = [pt for pt in set(cls_forced) if not dominated_by(pt, set(cls_opt))]
    print("FORCED points not dominated by OPTIONAL (should be none):", len(undom_opt_vs_forced))
