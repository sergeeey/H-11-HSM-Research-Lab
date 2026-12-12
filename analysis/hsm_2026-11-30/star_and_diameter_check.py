"""Checks for the time-wiring trade-off (02.12.2026).

(1) Bidirected star on n=4 (cost 12): is it (n-1)-robust, and what is its worst recovery time?
(2) For R = D = G (one graph used for repair and diagnosis), cost = 2|G|. Is the worst-case
    synchronous recovery time equal to the diameter of G (over strongly connected G)?

Run:  python star_and_diameter_check.py
"""

import random

from and_or_recovery import in_masks, robust_up_to, worst_recovery_time


def digraph_diameter(n, arcs):
    """Max over ordered pairs of shortest directed distance; None if not strongly connected."""
    INF = 10**9
    dist = [[INF] * n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0
    for j, i in arcs:
        dist[j][i] = 1
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if dist[i][k] + dist[k][j] < dist[i][j]:
                    dist[i][j] = dist[i][k] + dist[k][j]
    worst = 0
    for i in range(n):
        for j in range(n):
            if dist[i][j] >= INF:
                return None
            worst = max(worst, dist[i][j])
    return worst


def star_check(n=4):
    arcs = [(0, i) for i in range(1, n)] + [(i, 0) for i in range(1, n)]
    Rm = in_masks(arcs, n)
    Dm = in_masks(arcs, n)
    robust = robust_up_to(Rm, Dm, n, n - 1)
    tau = worst_recovery_time(Rm, Dm, n, n - 1)
    cost = 2 * len(arcs)
    print(f"   bidirected star n={n}: cost={cost}, (n-1)-robust={robust}, worst time={tau}")


def random_strong_digraph(n, rng, p=0.4):
    while True:
        arcs = [(j, i) for i in range(n) for j in range(n) if i != j and rng.random() < p]
        if digraph_diameter(n, arcs) is not None:
            return arcs


def diameter_check(trials=300, seed=7):
    rng = random.Random(seed)
    mismatch = 0
    checked = 0
    for _ in range(trials):
        n = rng.choice([4, 5, 6])
        arcs = random_strong_digraph(n, rng, p=rng.choice([0.3, 0.45, 0.6]))
        d = digraph_diameter(n, arcs)
        Rm = in_masks(arcs, n)
        Dm = in_masks(arcs, n)
        robust = robust_up_to(Rm, Dm, n, n - 1)
        tau = worst_recovery_time(Rm, Dm, n, n - 1)
        if not robust:
            continue
        checked += 1
        if tau != d:
            mismatch += 1
    print(
        f"   random strongly connected G with R=D: robust cases checked={checked}, tau!=diameter: {mismatch}"
    )


def main():
    print("== 1. Bidirected star ==")
    star_check(4)
    star_check(5)
    print("== 2. R = D = G: worst recovery time vs diameter ==")
    diameter_check()


if __name__ == "__main__":
    main()
