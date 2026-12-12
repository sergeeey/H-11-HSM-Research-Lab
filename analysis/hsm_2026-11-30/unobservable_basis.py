"""Exact unobservable subspace N = {x : c^T W x = 0 for all nonempty words W} (02.12.2026).

dim V = n - dim N, where V is the observability space of the reward (= Hankel rank, see hankel_exact.py).
N is invariant under M0 and M1 by construction (V is closed under right multiplication).
Prints an exact rational basis of N for chosen parameters and K.

Run:  python unobservable_basis.py
"""

from fractions import Fraction as F

from hankel_exact import Basis, idx, matrix, rowmul, PARAMS


def observability_rows(K, full, P):
    n = 3 * (K + 1)
    M0 = matrix(K, full, P, 0)
    M1 = matrix(K, full, P, 1)
    c = [F(0)] * n
    for k in range(K + 1):
        c[idx(k, 0)] = F(1)
    basis = Basis()
    queue = [rowmul(c, M0), rowmul(c, M1)]
    while queue:
        r = queue.pop()
        if basis.add(r):
            queue.append(rowmul(r, M0))
            queue.append(rowmul(r, M1))
    return [vec for _, vec in basis.items], M0, M1


def nullspace(rows, n):
    A = [list(r) for r in rows]
    pivots = []
    r = 0
    for col in range(n):
        piv = None
        for i in range(r, len(A)):
            if A[i][col] != 0:
                piv = i
                break
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        pv = A[r][col]
        A[r] = [x / pv for x in A[r]]
        for i in range(len(A)):
            if i != r and A[i][col] != 0:
                f = A[i][col]
                A[i] = [a - f * b for a, b in zip(A[i], A[r])]
        pivots.append(col)
        r += 1
        if r == len(A):
            break
    free = [cc for cc in range(n) if cc not in pivots]
    out = []
    for fc in free:
        x = [F(0)] * n
        x[fc] = F(1)
        for i, pc in enumerate(pivots):
            x[pc] = -A[i][fc]
        out.append(x)
    return out


def label(i):
    return f"(k={i // 3},{'GD1D2'[3 * 0 + (i % 3) * 0 + 0 : 0] or ['G', 'D1', 'D2'][i % 3]})"


def show(K, full, P, name):
    rows, M0, M1 = observability_rows(K, full, P)
    n = 3 * (K + 1)
    N = nullspace(rows, n)
    print(f"-- {name}: K={K} full={full}  dimV={len(rows)}  dimN={len(N)}")
    for x in N:
        terms = [f"{x[i]}*{['G', 'D1', 'D2'][i % 3]}@k{i // 3}" for i in range(n) if x[i] != 0]
        print("   " + " + ".join(terms))
    # invariance check: M_a N inside N  <=>  rows(V) annihilates M_a N
    for a, M in ((0, M0), (1, M1)):
        for x in N:
            y = [sum((M[i][j] * x[j] for j in range(n)), F(0)) for i in range(n)]
            for r in rows:
                assert sum(ri * yi for ri, yi in zip(r, y)) == 0, "invariance violated"
    print("   invariance under M0,M1 verified exactly")


if __name__ == "__main__":
    alt = PARAMS["alt1"]
    base = PARAMS["base"]
    for K in (1, 2):
        show(K, True, alt, "generic (alt1)")
        show(K, False, alt, "generic (alt1)")
    for K in (1, 2):
        show(K, True, base, "degenerate (base)")
