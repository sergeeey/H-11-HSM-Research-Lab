"""Reorganization check (02.12.2026): minimal number of added arcs that makes a damaged source
strongly connected component S recoverable, for a configuration with R = D = G (G not strongly
connected).

Claim (proposition P-reorg): the minimum is exactly 2 (one R-arc and one D-arc into the same node
of S, from a functional vertex outside S), whenever S != V and S is a source SCC of G.

Brute force: try all sets of 1 and 2 added arcs (each arc may be added to R or D) and find the
minimum that makes U = S free of traps.

Run:  python reorganization_check.py
"""

import random

from and_or_recovery import in_masks, largest_trap_in
from star_and_diameter_check import digraph_diameter  # noqa: F401  (import check only)


def source_sccs(n, arcs):
    """Strongly connected components with no incoming arcs from outside (sources of condensation)."""
    reach = [[False] * n for _ in range(n)]
    for i in range(n):
        reach[i][i] = True
    for j, i in arcs:
        reach[j][i] = True
    for k in range(n):
        for i in range(n):
            if reach[i][k]:
                for j in range(n):
                    if reach[k][j]:
                        reach[i][j] = True
    comps = []
    seen = set()
    for v in range(n):
        if v in seen:
            continue
        comp = [u for u in range(n) if reach[v][u] and reach[u][v]]
        seen.update(comp)
        comps.append(comp)
    sources = []
    for comp in comps:
        cset = set(comp)
        has_in = any((j not in cset) and (i in cset) for j, i in arcs)
        if not has_in:
            sources.append(comp)
    return sources


def min_added_arcs(n, arcs, U_mask, max_add=2):
    base_set = set(arcs)
    cand = [(j, i) for i in range(n) for j in range(n) if i != j and (j, i) not in base_set]
    layers = ["R", "D"]
    pool = [(lay, j, i) for lay in layers for (j, i) in cand]

    def trap_free(extra):
        R = [(j, i) for (j, i) in arcs]
        D = [(j, i) for (j, i) in arcs]
        for lay, j, i in extra:
            if lay == "R":
                R.append((j, i))
            else:
                D.append((j, i))
        Rm = in_masks(R, n)
        Dm = in_masks(D, n)
        return largest_trap_in(U_mask, Rm, Dm, n) == 0

    if trap_free([]):
        return 0
    for add in range(1, max_add + 1):
        # combinations of pool of size `add`
        import itertools

        for combo in itertools.combinations(pool, add):
            # a combination must not add the same arc to both layers twice in a useless way; fine
            if trap_free(combo):
                return add
    return None


def main():
    rng = random.Random(11)
    results = {}
    trials = 0
    while trials < 60:
        n = rng.choice([4, 5])
        arcs = [(j, i) for i in range(n) for j in range(n) if i != j and rng.random() < 0.3]
        if digraph_diameter(n, arcs) is not None:
            continue  # need non-strong G so that a source SCC exists
        srcs = source_sccs(n, arcs)
        for S in srcs:
            if len(S) == n:
                continue
            U = 0
            for v in S:
                U |= 1 << v
            # only the damaged source SCC itself (other vertices functional)
            add = min_added_arcs(n, arcs, U, max_add=2)
            results.setdefault(add, 0)
            results[add] += 1
        trials += 1
    print("   minimal number of added arcs to recover a damaged source SCC (R = D = G):")
    for k in sorted(results, key=lambda x: (x is None, x)):
        print(f"     added={k}: cases={results[k]}")


if __name__ == "__main__":
    main()
