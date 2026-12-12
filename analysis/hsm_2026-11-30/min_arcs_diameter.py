"""Minimum number of arcs of a strongly connected digraph (2-cycles allowed) on n vertices with
directed diameter <= d, by exhaustive search for n = 4, 5 (02.12.2026).

Used only to tabulate the time-wiring trade-off for R = D = G (cost = 2|G|, worst recovery time
= diameter(G)). Not a literature result; compare with the literature separately.

Run:  python min_arcs_diameter.py
"""

import itertools


def diameter_bits(n, arcs):
    """Directed diameter via bitset BFS; None if not strongly connected."""
    out_mask = [0] * n
    for j, i in arcs:
        out_mask[j] |= 1 << i
    full = (1 << n) - 1
    worst = 0
    for s in range(n):
        reached = 1 << s
        frontier = 1 << s
        steps = 0
        while reached != full:
            nxt = 0
            f = frontier
            while f:
                low = f & -f
                v = low.bit_length() - 1
                nxt |= out_mask[v]
                f ^= low
            nxt &= ~reached
            if nxt == 0:
                return None
            reached |= nxt
            frontier = nxt
            steps += 1
        worst = max(worst, steps)
    return worst


def min_arcs_for_diameter(n, d_max):
    pairs = [(j, i) for i in range(n) for j in range(n) if i != j]
    m_lo = n  # strongly connected needs >= n arcs
    result = {}
    for m in range(m_lo, len(pairs) + 1):
        found = None
        for comb in itertools.combinations(pairs, m):
            d = diameter_bits(n, comb)
            if d is not None and d <= d_max:
                found = comb
                break
        if found is not None:
            result[d_max] = (m, found)
            return result
    return result


def main():
    for n in (4, 5):
        print(f"== n={n}: min arcs of strong digraph with diameter <= d ==")
        for d in range(1, n):
            res = min_arcs_for_diameter(n, d)
            if d in res:
                m, example = res[d]
                print(f"   d={d}: min arcs={m}, cost(R=D)={2 * m}, example={example}")
            else:
                print(f"   d={d}: none")


if __name__ == "__main__":
    main()
