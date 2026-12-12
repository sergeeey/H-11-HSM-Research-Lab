"""Lifetime of the organization as a function of size n, damage probability p and capacity b (03.12.2026).

Reduction (valid when the only trap is V, e.g. R = D strongly connected, or complete graphs):
  the number k of damaged components is a Markov chain on {0..n}; n is absorbing (death).
  Per step: repair m = min(b, k) components (all damaged ones are repairable whenever at least one
  functional neighbour exists, which holds for k <= n-1 on complete graphs; for b = 1 the repair
  count is 1 for every topology with no proper trap); then each functional component fails with
  probability p independently: k' = (k - m) + Bin(n - (k - m), p).

Checks:
  - reproduces capacity_and_damage.py values (n=3, p=0.05, b=1: E[T] = 6966.11; complete b=2: 8000);
  - complete graph with b >= n-1: E[T] = p^(-n) exactly (death = all n damaged in one step).

Run:  python count_chain.py
"""

import math

import numpy as np


def lifetime_count_chain(n, p, b):
    """E[T] from k=0 to absorption at k=n. Returns float."""
    # transition on living states 0..n-1
    living = list(range(n))
    idx = {k: i for i, k in enumerate(living)}
    Q = np.zeros((n, n))
    for k in living:
        m = min(b, k)
        k1 = k - m
        f = n - k1
        for r in range(f + 1):
            pr = math.comb(f, r) * (p**r) * ((1 - p) ** (f - r))
            k2 = k1 + r
            if k2 < n:
                Q[idx[k], idx[k2]] += pr
    h = np.linalg.solve(np.eye(n) - Q, np.ones(n))
    return float(h[idx[0]])


def main():
    print("== check against capacity_and_damage.py ==")
    print(f"   n=3 p=0.05 b=1: {lifetime_count_chain(3, 0.05, 1):.2f} (expected 6966.11)")
    print(f"   n=4 p=0.05 b=1: {lifetime_count_chain(4, 0.05, 1):.2f} (expected 102455.92)")
    print(f"   n=5 p=0.05 b=1: {lifetime_count_chain(5, 0.05, 1):.2f} (expected 1190068.17)")
    print(
        f"   n=3 p=0.05 b=2 (complete): {lifetime_count_chain(3, 0.05, 2):.2f} (expected 8000.00)"
    )

    print("\n== complete graph, b >= n-1: E[T] vs p^(-n) ==")
    for n in (3, 5, 8):
        for p in (0.05, 0.1):
            e = lifetime_count_chain(n, p, n - 1)
            print(f"   n={n} p={p}: E[T]={e:.6g}, p^(-n)={p ** (-n):.6g}")

    print("\n== growth in n: (1/n) ln E[T] for b=1 (topology-independent) and b=2 ==")
    for p in (0.05, 0.1):
        print(f"   p={p}: ln(1/p)={math.log(1 / p):.4f}")
        for b in (1, 2):
            vals = []
            for n in (6, 10, 14, 18):
                e = lifetime_count_chain(n, p, b)
                vals.append((n, e, math.log(e) / n))
            s = ", ".join(f"n={n}: E={e:.3g}, lnE/n={r:.3f}" for n, e, r in vals)
            print(f"      b={b}: {s}")


if __name__ == "__main__":
    main()
