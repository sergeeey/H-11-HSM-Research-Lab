"""Proportional capacity b = floor(alpha*n) with high precision (03.12.2026).

Question: for which alpha is ln E[T]/n tending to ln(1/p) (exponential regime, full repair) and for
which does it vanish (bounded lifetime)?

Run:  python count_precise_alpha.py
"""

import math

import mpmath as mp

from count_precise import lifetime_precise


def main():
    p = 0.05
    print(f"ln(1/p) = {math.log(1 / p):.4f}, p = {p}")
    for alpha in (0.02, 0.05, 0.1, 0.25, 0.5):
        row = []
        for n in (8, 16, 24, 32):
            b = max(1, math.floor(alpha * n))
            e = lifetime_precise(n, p, b)
            val = float(mp.log(e)) / n
            row.append(f"n={n}(b={b}): {val:.3f}")
        print(f"   alpha={alpha}: " + "  ".join(row))


if __name__ == "__main__":
    main()
