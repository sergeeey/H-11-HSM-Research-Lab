"""Boundary table T*(s, e0): where the optimal repair allocation leaves full concentration (02.12.2026).

Three optimal regimes are distinguished at each (s, e0, T):
  'D1' : all budget to the shallow channel (r2 = 0)            -- early recovery
  'D2' : all budget to the deep channel (r1 = 0)               -- conservation for deep exit
  'mix': interior split (0 < r1 < s, r1 != s/2 not required)    -- balanced
Split grid includes the endpoints r1 = 0 and r1 = s.

Run:  python boundary_table.py
"""

from fractions import Fraction as F

from horizon_threshold import fmax_float


def regime(K, d0, eta, e0, s, T, grid_n=12):
    splits = [F(0)] + [s * F(j, grid_n) for j in range(1, grid_n + 1)]
    vals = {}
    for r1 in splits:
        vals[r1] = fmax_float(K, (d0, eta, e0, r1, s - r1), T)
    best = max(vals, key=lambda t: vals[t])
    if best == s:
        return "D1", vals[best] - vals[s]
    if best == F(0):
        return "D2", vals[best] - vals[s]
    return "mix", vals[best] - vals[s]


if __name__ == "__main__":
    d0, eta, K = F(1, 5), F(1, 10), 2
    Ts = [4, 6, 8, 10, 12, 14]
    budgets = [F(1, 4), F(1, 2), F(3, 4), F(1)]
    e0s = [F(1, 10), F(3, 10), F(1, 2), F(3, 5), F(4, 5)]
    print(f"K={K}, d0={d0}, eta={eta}; entry: regime at T (gain over concentration)")
    for s in budgets:
        for e0 in e0s:
            cells = []
            for T in Ts:
                reg, gain = regime(K, d0, eta, e0, s, T)
                cells.append(f"T{T}:{reg}{'' if reg == 'D1' else f'({gain:+.3f})'}")
            print(f"s={str(s):>4} e0={str(e0):>4}  " + "  ".join(cells))
