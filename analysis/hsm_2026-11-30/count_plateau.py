"""Does E[T] saturate in n for fixed capacity b? High-precision check at larger n (03.12.2026).

Run:  python count_plateau.py
"""

import mpmath as mp

from count_precise import lifetime_precise


def main():
    p = 0.05
    for b in (1, 2, 3):
        row = []
        prev = None
        for n in (32, 48, 64):
            e = lifetime_precise(n, p, b)
            growth = "" if prev is None else f" (ratio to prev {mp.nstr(e / prev, 4)})"
            row.append(f"n={n}: E={mp.nstr(e, 5)}{growth}")
            prev = e
        print(f"   b={b}: " + "  ".join(row))


if __name__ == "__main__":
    main()
