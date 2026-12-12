"""Exact recovery time from a single functional component vs topology and capacity b (03.12.2026).

Claims tested:
  complete graph (R = D = complete): tau = ceil((n-1)/b) exactly (all damaged nodes available);
  ring (R = D = cycle):               tau = n-1 for every b (only one node is available per step).

Run:  python topology_capacity_time.py
"""

import math

from and_or_recovery import in_masks
from capacity_and_damage import min_time_capacity


def complete_arcs(n):
    return [(j, i) for i in range(n) for j in range(n) if i != j]


def ring_arcs(n):
    return [(j, (j + 1) % n) for j in range(n)]


def main():
    for n in (4, 5, 6, 7):
        full = (1 << n) - 1
        U = full & ~1  # only node 0 functional
        Rc = in_masks(complete_arcs(n), n)
        Rr = in_masks(ring_arcs(n), n)
        row = []
        for b in (1, 2, 3):
            tc = min_time_capacity(U, Rc, Rc, n, b)
            tr = min_time_capacity(U, Rr, Rr, n, b)
            row.append(
                f"b={b}: complete={tc} (formula {math.ceil((n - 1) / b)}), ring={tr} (n-1={n - 1})"
            )
        print(f"   n={n}: " + " | ".join(row))


if __name__ == "__main__":
    main()
