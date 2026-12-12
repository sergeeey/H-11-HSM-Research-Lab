"""Two-layer (repair R + diagnosis D) AND-OR recovery model of a functional organization (02.12.2026).

Model
-----
n components. Arc j->i in R: j can repair i (needs j functional).
Arc j->i in D: j can detect damage of i (needs j functional).
A damaged component i becomes functional at the next step iff
    (some R-in-neighbour of i is functional)  AND  (some D-in-neighbour of i is functional).
Self-arcs are forbidden.

Trap (candidate closed unrecoverable set): nonempty T such that every i in T satisfies
    Rin(i) subset of T   OR   Din(i) subset of T.
Claim A: unrecovered set from damage U = largest trap contained in U (union of traps is a trap).
Claim B: U is recoverable  <=>  no nonempty trap T subset of U.
Claim C: the organization is k-robust  <=>  no trap of size <= k.

Run:  python and_or_recovery.py
"""

import itertools
import random

import numpy as np


def in_masks(arcs, n):
    """arcs: iterable of (j, i) meaning j -> i. Returns bitmask of in-neighbours per node."""
    m = [0] * n
    for j, i in arcs:
        m[i] |= 1 << j
    return m


def is_trap(T, Rm, Dm, n):
    for i in range(n):
        if (T >> i) & 1:
            if (Rm[i] & ~T) != 0 and (Dm[i] & ~T) != 0:
                return False
    return True


def all_traps(Rm, Dm, n):
    return [T for T in range(1, 1 << n) if is_trap(T, Rm, Dm, n)]


def largest_trap_in(U, Rm, Dm, n):
    """Union of all traps contained in U (union of traps is a trap, so this is the largest one)."""
    out = 0
    for T in all_traps(Rm, Dm, n):
        if (T & ~U) == 0:
            out |= T
    return out


def simulate(U, Rm, Dm, n, with_steps=False):
    """Synchronous repair dynamics. Returns the final damaged mask (and steps if requested).

    WHY: a damaged i is repaired at a step iff it has a functional R-in neighbour AND a
    functional D-in neighbour. Functional neighbour j <=> bit j not in dam, so the test is
    (Rm[i] & ~dam) != 0 (not "!= Rm[i]", which was the bug fixed on 02.12.2026, E48).
    """
    dam = U
    steps = 0
    while True:
        new = dam
        for i in range(n):
            if (dam >> i) & 1:
                rep_ok = (Rm[i] & ~dam) != 0  # some R-in neighbour functional
                det_ok = (Dm[i] & ~dam) != 0  # some D-in neighbour functional
                if rep_ok and det_ok:
                    new &= ~(1 << i)
        if new == dam:
            return (dam, steps) if with_steps else dam
        dam = new
        steps += 1


def robust_up_to(Rm, Dm, n, k):
    """True iff there is no nonempty trap of size <= k (Claim C)."""
    for T in range(1, 1 << n):
        if bin(T).count("1") <= k and is_trap(T, Rm, Dm, n):
            return False
    return True


def worst_recovery_time(Rm, Dm, n, k):
    """Max synchronous steps to full recovery over all damage sets of size <= k.

    Returns None if some damage set of size <= k is not recoverable."""
    worst = 0
    for U in range(1, 1 << n):
        if bin(U).count("1") > k:
            continue
        final, steps = simulate(U, Rm, Dm, n, with_steps=True)
        if final != 0:
            return None
        worst = max(worst, steps)
    return worst


def derangements(n):
    """All permutations sigma of range(n) without fixed points (self-arcs forbidden)."""
    out = []
    for p in itertools.permutations(range(n)):
        if all(p[i] != i for i in range(n)):
            out.append(p)
    return out


def min_cost_family_times(n):
    """Cost-2n configurations: exactly one R-in and one D-in neighbour per node, i.e. a pair of
    derangements (p_R, p_D). Among them: those robust for k = n-1, and the minimal worst-case
    recovery time over that robust subfamily."""
    ders = derangements(n)
    results = []
    for pR in ders:
        Rm = [1 << pR[i] for i in range(n)]
        for pD in ders:
            Dm = [1 << pD[i] for i in range(n)]
            if not robust_up_to(Rm, Dm, n, n - 1):
                continue
            tau = worst_recovery_time(Rm, Dm, n, n - 1)
            results.append((tau, pR, pD))
    results.sort()
    return results


def check_theorems_random(trials=3000, n_max=6, seed=1):
    rng = random.Random(seed)
    bad = 0
    for _ in range(trials):
        n = rng.randint(2, n_max)
        Rm = [0] * n
        Dm = [0] * n
        for i in range(n):
            for j in range(n):
                if i != j:
                    if rng.random() < 0.35:
                        Rm[i] |= 1 << j
                    if rng.random() < 0.35:
                        Dm[i] |= 1 << j
        U = rng.randrange(1, 1 << n)
        sim = simulate(U, Rm, Dm, n)
        trap = largest_trap_in(U, Rm, Dm, n)
        if sim != trap:
            bad += 1
    return trials, bad


def min_k_robust_cost(n, k):
    """Exhaustive minimum of |R|+|D| over all (R, D) on n nodes with no trap of size 1..k.

    Vectorised over D for each R. Returns (min_cost, example_R_arcs, example_D_arcs, count_optimal_pairs).
    """
    pairs = [(j, i) for i in range(n) for j in range(n) if i != j]
    m = len(pairs)
    subsets_small = [T for T in range(1, 1 << n) if bin(T).count("1") <= k]

    def encode(mask_idx):
        arcs = [pairs[b] for b in range(m) if (mask_idx >> b) & 1]
        return arcs

    # Precompute, for every graph G (as mask over m arcs), its in-masks and the
    # per-(subset, node) indicator "Gin(i) subset of T".
    total = 1 << m
    in_all = np.zeros((total, n), dtype=np.int64)
    arc_count = np.zeros(total, dtype=np.int64)
    for g in range(total):
        arcs = encode(g)
        arc_count[g] = len(arcs)
        mm = in_masks(arcs, n)
        in_all[g] = mm
    # indicator[g, s, i] = (Gin(i) & ~T_s) == 0 for subset index s
    S = len(subsets_small)
    Tarr = np.array(subsets_small, dtype=np.int64)
    ind = np.zeros((total, S, n), dtype=bool)
    for s, T in enumerate(subsets_small):
        ind[:, s, :] = (in_all & ~T) == 0
    # node i must be in T for the trap condition to bite; membership matrix
    member = np.zeros((S, n), dtype=bool)
    for s, T in enumerate(subsets_small):
        for i in range(n):
            member[s, i] = bool((T >> i) & 1)

    best = None
    best_pairs = []
    for r in range(total):
        # for each D: trap(T) iff for all i in T: indR[r,s,i] or indD[d,s,i]
        indR = ind[r]  # (S, n)
        # condition fails (not a trap) at (s,i) if member and not(indR or indD)
        # Compute for all d simultaneously: fail[d,s] = any_i member[s,i] & ~(indR[s,i] | ind[d,s,i])
        ok_node = indR[None, :, :] | ind  # (total, S, n)
        bad_node = member[None, :, :] & ~ok_node
        is_trap_d = ~bad_node.any(axis=2)  # (total, S): subset s is a trap for pair (r,d)
        no_trap = ~is_trap_d.any(axis=1)  # (total,)
        costs = arc_count[r] + arc_count
        valid = np.where(no_trap)[0]
        if valid.size:
            c = costs[valid]
            cmin = int(c.min())
            if best is None or cmin < best:
                best = cmin
                best_pairs = []
            if cmin == best:
                for d in valid[c == cmin][:50]:
                    best_pairs.append((r, int(d)))
    count_total = 0
    return best, best_pairs, pairs


def decode(g, pairs):
    return [pairs[b] for b in range(len(pairs)) if (g >> b) & 1]


def cycle_arcs(n):
    return [(j, (j + 1) % n) for j in range(n)]


def report_cycle(n):
    Rm = in_masks(cycle_arcs(n), n)
    Dm = in_masks(cycle_arcs(n), n)
    fails = {}
    for k in range(1, n):
        ok = True
        for T in range(1, 1 << n):
            if bin(T).count("1") <= k and is_trap(T, Rm, Dm, n):
                ok = False
                break
        fails[k] = ok
    return fails


def main():
    print("== 1. Verify Claim A (unrecovered set = largest trap in U), random graphs ==")
    trials, bad = check_theorems_random()
    print(f"   trials={trials}, mismatches={bad}")

    print("\n== 2. Minimal |R|+|D| for k-robustness (exhaustive) ==")
    for n in (2, 3, 4):
        for k in range(1, n):
            best, ex, pairs = min_k_robust_cost(n, k)
            if best is None:
                print(f"   n={n} k={k}: no robust configuration")
                continue
            R_arcs = decode(ex[0][0], pairs)
            D_arcs = decode(ex[0][1], pairs)
            print(
                f"   n={n} k={k}: min cost={best} (2n={2 * n}), example |R|={len(R_arcs)} |D|={len(D_arcs)},"
                f" optimal-pair samples={len(ex)}"
            )

    print("\n== 3. Two directed Hamiltonian cycles (R = D = ring): which k are robust? ==")
    for n in range(3, 8):
        f = report_cycle(n)
        robust_k = [k for k, ok in f.items() if ok]
        print(f"   n={n}: cost={2 * n}, robust for k in {robust_k} (k<=n-1 tested)")

    print("\n== 4. Cost-2n configurations (pairs of derangements): worst recovery time, k=n-1 ==")
    for n in range(3, 7):
        res = min_cost_family_times(n)
        if not res:
            print(f"   n={n}: no robust cost-2n configuration")
            continue
        best_tau = res[0][0]
        count_best = sum(1 for r in res if r[0] == best_tau)
        ring_tau = worst_recovery_time(
            in_masks(cycle_arcs(n), n), in_masks(cycle_arcs(n), n), n, n - 1
        )
        print(
            f"   n={n}: robust cost-2n pairs={len(res)}, min worst-time={best_tau}, "
            f"pairs achieving it={count_best}, ring worst-time={ring_tau}"
        )


if __name__ == "__main__":
    main()
