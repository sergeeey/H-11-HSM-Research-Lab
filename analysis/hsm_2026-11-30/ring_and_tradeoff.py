"""Follow-up checks for and_or_recovery.py (02.12.2026).

(a) Cost-2n robust configurations are exactly R = D = one directed Hamiltonian cycle?
(b) Trade-off on n = 4: minimal |R|+|D| (general R, D, not only cost 2n) such that the
    configuration is (n-1)-robust AND worst-case recovery time <= tau.

Run:  python ring_and_tradeoff.py
"""

import itertools
import time

from and_or_recovery import (
    derangements,
    in_masks,
    robust_up_to,
    worst_recovery_time,
)


def hamiltonian_cycles(n):
    """Directed Hamiltonian cycles on n labelled vertices, as successor-permutations.
    A cycle is determined by the sequence starting at 0: 0 -> a1 -> ... -> a_{n-1} -> 0."""
    out = []
    for perm in itertools.permutations(range(1, n)):
        seq = (0,) + perm
        succ = [0] * n
        for idx in range(n):
            succ[seq[idx]] = seq[(idx + 1) % n]
        out.append(tuple(succ))
    return out


def check_a(n):
    """Set equality: robust cost-2n pairs (pR, pD) vs diagonal pairs (C, C) over Hamiltonian C.

    The R-in-neighbour of i under cycle with successor map s is the predecessor of i,
    i.e. p(i) = s^{-1}(i). We build masks directly from the successor map."""
    ders = derangements(n)
    cycles = hamiltonian_cycles(n)

    def pred_masks_from_succ(succ):
        m = [0] * n
        for j in range(n):
            m[succ[j]] |= 1 << j
        return m

    robust_pairs = set()
    for pR in ders:
        Rm = [1 << pR[i] for i in range(n)]  # pR as "in-neighbour of i is pR[i]"
        for pD in ders:
            Dm = [1 << pD[i] for i in range(n)]
            if robust_up_to(Rm, Dm, n, n - 1):
                robust_pairs.add((pR, pD))

    diagonal = set()
    for c in cycles:
        pred = [0] * n
        for j in range(n):
            pred[c[j]] = j
        diagonal.add((tuple(pred), tuple(pred)))
    return len(robust_pairs), len(diagonal), robust_pairs == diagonal


def all_graph_masks(n):
    """All arc sets on n vertices (no self-arcs) as in-mask lists."""
    pairs = [(j, i) for i in range(n) for j in range(n) if i != j]
    m = len(pairs)
    for g in range(1 << m):
        arcs = [pairs[b] for b in range(m) if (g >> b) & 1]
        yield len(arcs), in_masks(arcs, n), arcs


def check_b_n4(max_cost=12):
    """For n=4: for each cost c (from 8 to max_cost) and each pair (R,D) with |R|+|D| = c that is
    3-robust, record the minimal worst-case recovery time."""
    n = 4
    graphs = list(all_graph_masks(n))  # 4096 graphs
    by_size = {}
    for size, Rm, arcs in graphs:
        by_size.setdefault(size, []).append((tuple(Rm), arcs))
    best = {}  # cost -> (min_tau, example)
    t0 = time.time()
    for c in range(2 * n, max_cost + 1):
        best_tau = None
        ex = None
        count_robust = 0
        for a in range(0, c + 1):
            b = c - a
            if a not in by_size or b not in by_size:
                continue
            for Rt, _ in by_size[a]:
                for Dt, _ in by_size[b]:
                    Rm = list(Rt)
                    Dm = list(Dt)
                    if not robust_up_to(Rm, Dm, n, n - 1):
                        continue
                    count_robust += 1
                    tau = worst_recovery_time(Rm, Dm, n, n - 1)
                    if tau is None:
                        continue
                    if best_tau is None or tau < best_tau:
                        best_tau = tau
                        ex = (Rt, Dt)
        best[c] = (best_tau, count_robust, ex)
        print(
            f"   cost={c}: robust pairs={count_robust}, min worst-time={best_tau}"
            f" (elapsed {time.time() - t0:.0f}s)"
        )
    return best


def main():
    print("== (a) Robust cost-2n configurations vs diagonal Hamiltonian cycles ==")
    for n in (3, 4, 5, 6):
        nr, nd, eq = check_a(n)
        print(f"   n={n}: robust cost-2n pairs={nr}, Hamiltonian cycles={nd}, sets equal={eq}")

    print("\n== (b) n=4: min worst-case recovery time for (3)-robust configs by cost ==")
    check_b_n4(max_cost=11)


if __name__ == "__main__":
    main()
