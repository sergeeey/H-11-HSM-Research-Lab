"""Exact check of the structural theorems for the unobservable subspace N (02.12.2026).

Predicted bases (proved analytically in RESULTS_structural_memory_2026-12-02c.md):
  full repair, generic (r1 != r2, r2 != 0, eta != 0, 1-d_k != 0):   N = span{u1, u2}, dim 2
  full repair, r1 == r2 (r != 0):                                    N = S_r, dim K+2
  full repair, r2 == 0:                                              N = span{e_D2,k (all k), u1}, dim K+2
  partial repair, r1 != 0, r2 != 0, eta != 0:                        N = span{u1, v, u2} (K>=2), dim 3
                                                                      N = span{u1, u2} (K=1), dim 2
Test: every predicted basis vector annihilated by all reward functionals (so it lies in N),
and dim N equals the predicted dimension. Exact rational arithmetic.

Run:  python theorem_check.py
"""

from fractions import Fraction as F

from hankel_exact import observable_dim, idx, matrix, rowmul, Basis
from unobservable_basis import observability_rows, nullspace


def e(K, h, k):
    v = [F(0)] * (3 * (K + 1))
    v[idx(k, h)] = F(1)
    return v


def sub(x, y):
    return [a - b for a, b in zip(x, y)]


def pred_full_generic(K):
    return [sub(e(K, 1, K - 1), e(K, 1, K)), sub(e(K, 2, K - 1), e(K, 2, K))]


def pred_full_r1eqr2(K):
    vs = [sub(e(K, 1, j), e(K, 2, j)) for j in range(K - 1)]
    vs += [
        sub(e(K, 1, K - 1), e(K, 1, K)),
        sub(e(K, 2, K - 1), e(K, 2, K)),
        sub(e(K, 1, K - 1), e(K, 2, K - 1)),
    ]
    return vs


def pred_full_r2zero(K):
    vs = [e(K, 2, k) for k in range(K + 1)]
    vs.append(sub(e(K, 1, K - 1), e(K, 1, K)))
    return vs


def pred_partial(K):
    vs = [sub(e(K, 1, K - 1), e(K, 1, K)), sub(e(K, 2, K - 1), e(K, 2, K))]
    if K >= 2:
        vs.append(sub(e(K, 2, K - 2), e(K, 2, K - 1)))
    return vs


def annihilated(vectors, rows):
    for x in vectors:
        for r in rows:
            if sum(ri * xi for ri, xi in zip(r, x)) != 0:
                return False
    return True


def check(label, K, full, P, pred, pred_dim):
    rows, _, _ = observability_rows(K, full, P)
    n = 3 * (K + 1)
    N = nullspace(rows, n)
    dimN = len(N)
    ok_sub = annihilated(pred, rows)
    ok_dim = dimN == pred_dim
    status = "OK" if (ok_sub and ok_dim) else "MISMATCH"
    print(
        f"{status:9s} {label:28s} K={K} dimV={len(rows)} dimN={dimN} predN={pred_dim} pred_in_N={ok_sub}"
    )
    return ok_sub and ok_dim


if __name__ == "__main__":
    from hankel_exact import PARAMS  # noqa: F401

    eta, d0, e0 = F(1, 10), F(1, 5), F(3, 10)
    gen = (d0, eta, e0, F(1, 2), F(1, 3))
    eq = (d0, eta, e0, F(1, 2), F(1, 2))
    r2z = (d0, eta, e0, F(1, 2), F(0))
    r1z = (d0, eta, e0, F(0), F(1, 2))

    all_ok = True
    print("== full repair ==")
    for K in range(1, 6):
        all_ok &= check("generic r1!=r2,r2!=0", K, True, gen, pred_full_generic(K), 2)
        all_ok &= check("r1==r2", K, True, eq, pred_full_r1eqr2(K), K + 2)
        all_ok &= check("r2==0", K, True, r2z, pred_full_r2zero(K), K + 2)
        all_ok &= check("r1==0 (generic class)", K, True, r1z, pred_full_generic(K), 2)
    print("== partial repair ==")
    for K in range(1, 6):
        pdim = 3 if K >= 2 else 2
        all_ok &= check("generic r1,r2!=0", K, False, gen, pred_partial(K), pdim)
    print("ALL PREDICTIONS CONFIRMED" if all_ok else "SOME PREDICTIONS FAILED")
