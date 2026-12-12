"""Fine critical-horizon scan (02.12.2026).

For fixed K=2, d0=1/5, eta=1/10 and budget s, scan horizons T=4..14 and a fine split grid.
Record: argmax split r1*(T), gain G(T) = Fmax(r1*) - Fmax(concentration), and the first horizon
T* where the argmax leaves concentration by more than 1e-9.

Run:  python horizon_threshold_fine.py
"""

from fractions import Fraction as F

from horizon_threshold import fmax_float


def first_crossover(K, d0, eta, e0, s, Ts, grid_n=12):
    splits = [s * F(j, grid_n) for j in range(1, grid_n + 1)]
    rows = []
    t_star = None
    for T in Ts:
        vals = {}
        for r1 in splits:
            vals[r1] = fmax_float(K, (d0, eta, e0, r1, s - r1), T)
        conc = vals[s]
        best_r1 = max(vals, key=lambda t: vals[t])
        gain = vals[best_r1] - conc
        rows.append((T, best_r1, gain))
        if t_star is None and gain > 1e-9:
            t_star = T
    return t_star, rows


if __name__ == "__main__":
    d0, eta = F(1, 5), F(1, 10)
    Ts = list(range(4, 15))
    for s in (F(1, 2), F(5, 6)):
        for e0 in (F(3, 10), F(3, 5)):
            t_star, rows = first_crossover(2, d0, eta, e0, s, Ts)
            print(f"s={s} e0={e0}: T*={t_star}")
            print("   " + "  ".join(f"T{T}:r1*={str(r)} G={g:.4f}" for T, r, g in rows))
