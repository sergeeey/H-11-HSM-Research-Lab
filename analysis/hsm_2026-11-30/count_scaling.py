"""Scaling of the lifetime E[T] with size n (03.12.2026), complete-graph count chain (see count_chain.py).

Regimes compared:
  - fixed capacity b (b = 1, 2, 3): does E[T] keep growing with n, or saturate?
  - proportional capacity b = alpha*n (alpha in {0.25, 0.5, 0.75, 1.0}): growth rate of ln E[T]/n.

Run:  python count_scaling.py
"""

import math

from count_chain import lifetime_count_chain


def main():
    p = 0.05
    print(f"== fixed capacity b, p={p}: E[T] vs n ==")
    for b in (1, 2, 3):
        row = []
        for n in (6, 10, 16, 24, 32, 40):
            e = lifetime_count_chain(n, p, b)
            row.append(f"n={n}:{e:.3g}")
        print(f"   b={b}: " + "  ".join(row))

    print(f"\n== proportional capacity b = alpha*n, p={p}: ln(E[T])/n vs n ==")
    for alpha in (0.25, 0.5, 0.75, 1.0):
        row = []
        for n in (8, 16, 24, 32):
            b = max(1, math.floor(alpha * n))
            e = lifetime_count_chain(n, p, b)
            row.append(f"n={n}(b={b}): {math.log(e) / n:.3f}")
        print(f"   alpha={alpha}: " + "  ".join(row))
    print(f"   ln(1/p) = {math.log(1 / p):.4f}")


if __name__ == "__main__":
    main()
