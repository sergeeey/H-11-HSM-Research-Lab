"""Theorem 3 check over ALL functions (02.12.2026).

At cost 2n every node has exactly one R-in and one D-in neighbour, so the configuration is a pair
of fixed-point-free FUNCTIONS p_R, p_D: {0..n-1} -> {0..n-1} (not necessarily bijections).
This script enumerates all such pairs (n-1 choices per node per layer) and tests
(n-1)-robustness, then reports which pairs are robust and whether they are exactly the
diagonal pairs (C, C) over directed Hamiltonian cycles C.

Necessary counting filter (used only to skip pairs quickly, and it is itself a consequence of
robustness for V\\{x}): for each x there must be some i with p_R(i) = p_D(i) = x.

Run:  python functions_check.py
"""

import itertools

from and_or_recovery import robust_up_to


def fixed_point_free_functions(n):
    choices = [[j for j in range(n) if j != i] for i in range(n)]
    for combo in itertools.product(*choices):
        yield combo


def hamiltonian_cycle_pred_pairs(n):
    out = set()
    for perm in itertools.permutations(range(1, n)):
        seq = (0,) + perm
        pred = [0] * n
        for idx in range(n):
            pred[seq[(idx + 1) % n]] = seq[idx]
        out.add(tuple(pred))
    return out


def check(n):
    funcs = list(fixed_point_free_functions(n))
    diagonal = hamiltonian_cycle_pred_pairs(n)
    robust = []
    passed_filter = 0
    for pR in funcs:
        for pD in funcs:
            ok_count = True
            for x in range(n):
                if not any(pR[i] == x and pD[i] == x for i in range(n)):
                    ok_count = False
                    break
            if not ok_count:
                continue
            passed_filter += 1
            Rm = [1 << pR[i] for i in range(n)]
            Dm = [1 << pD[i] for i in range(n)]
            if robust_up_to(Rm, Dm, n, n - 1):
                robust.append((pR, pD))
    diag_pairs = {(c, c) for c in diagonal}
    robust_set = set(robust)
    print(
        f"   n={n}: function pairs={len(funcs) ** 2}, passed counting filter={passed_filter},"
        f" (n-1)-robust={len(robust)}, diagonal Hamiltonian pairs={len(diag_pairs)},"
        f" robust == diagonal: {robust_set == diag_pairs}"
    )
    # Every robust pair must have p_R = p_D (sanity) and be a bijection
    all_equal = all(pR == pD for pR, pD in robust)
    bijective = all(len(set(pR)) == n for pR, _ in robust)
    print(f"      all robust pairs have p_R == p_D: {all_equal}; all are bijections: {bijective}")


def main():
    for n in (3, 4, 5):
        check(n)


if __name__ == "__main__":
    main()
