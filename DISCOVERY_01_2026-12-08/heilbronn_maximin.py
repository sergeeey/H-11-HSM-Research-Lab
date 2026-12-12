#!/usr/bin/env python3
"""Heilbronn-type maximin search in the unit cube/square (DISCOVERY-01, 2026-12-08).

Problem: choose n points x_1..x_n in [0,1]^d and maximize
    V(x) = min over all (d+1)-subsets of |det(edge vectors)| / d!
d = 2: triangle areas in the unit square (control C1, compared with exact values).
d = 3: tetrahedron volumes in the unit cube (main experiment D2).

Method: multistart. Each local solve is SLSQP on the epigraph form
    maximize t  subject to  s_q * D_q(x) / d! >= t  for all simplices q,  0 <= x <= 1,
with signs s_q frozen from the current configuration; the outer loop refreshes the
signs until the configuration stops improving. Gradients are analytic.

Output: JSON with, for each n, the best value, the sorted restart values (stability),
boundary statistics of the best configuration, and its coordinates.
"""

import argparse
import itertools
import json
import math
import time

import numpy as np
from scipy.optimize import minimize


def signed_dets(X, C, d):
    """Signed determinants of the edge matrices for every simplex in C."""
    P0 = X[C[:, 0]]
    A = X[C[:, 1:]] - P0[:, None, :]  # rows of each (d x d) matrix = edge vectors
    D = np.linalg.det(A)
    return D, A


def grads_rows(A, d):
    """G[q, k, :] = d det(A_q) / d(row k of A_q)."""
    G = np.empty_like(A)
    if d == 2:
        G[:, 0, 0] = A[:, 1, 1]
        G[:, 0, 1] = -A[:, 1, 0]
        G[:, 1, 0] = -A[:, 0, 1]
        G[:, 1, 1] = A[:, 0, 0]
    elif d == 3:
        G[:, 0, :] = np.cross(A[:, 1], A[:, 2])
        G[:, 1, :] = np.cross(A[:, 2], A[:, 0])
        G[:, 2, :] = np.cross(A[:, 0], A[:, 1])
    else:
        raise ValueError("only d = 2 or 3 implemented")
    return G


def dD_dX(G, C, n, d):
    """Gradient of each signed determinant with respect to every point: shape (m, n, d)."""
    m = C.shape[0]
    J = np.zeros((m, n, d))
    rows = np.arange(m)
    for k in range(1, d + 1):
        J[rows, C[:, k], :] = G[:, k - 1, :]
    J[rows, C[:, 0], :] = -G.sum(axis=1)
    return J


def local_solve(X0, C, d, fact, outer_max=10, maxiter=300):
    n = X0.shape[0]
    x = X0.copy()
    D, _ = signed_dets(x, C, d)
    best_val = float(np.min(np.abs(D)) / fact)
    best_x = x.copy()
    for _ in range(outer_max):
        D, _ = signed_dets(x, C, d)
        s = np.where(D >= 0.0, 1.0, -1.0)
        t0 = float(np.min(s * D) / fact)
        z0 = np.concatenate([x.ravel(), [t0]])

        def cons_f(z, s=s):
            xx = z[:-1].reshape(n, d)
            D_, _ = signed_dets(xx, C, d)
            return s * D_ / fact - z[-1]

        def cons_j(z, s=s):
            xx = z[:-1].reshape(n, d)
            _, A = signed_dets(xx, C, d)
            G = grads_rows(A, d)
            J = dD_dX(G, C, n, d).reshape(C.shape[0], n * d)
            return np.hstack([(s / fact)[:, None] * J, -np.ones((C.shape[0], 1))])

        obj_grad = np.zeros(n * d + 1)
        obj_grad[-1] = -1.0
        res = minimize(
            lambda z: -z[-1],
            z0,
            jac=lambda z: obj_grad,
            bounds=[(0.0, 1.0)] * (n * d) + [(None, None)],
            constraints=[{"type": "ineq", "fun": cons_f, "jac": cons_j}],
            method="SLSQP",
            options={"maxiter": maxiter, "ftol": 1e-13},
        )
        x_new = np.clip(res.x[:-1].reshape(n, d), 0.0, 1.0)
        D_new, _ = signed_dets(x_new, C, d)
        val_new = float(np.min(np.abs(D_new)) / fact)
        if val_new > best_val + 1e-12:
            best_val, best_x = val_new, x_new.copy()
            x = x_new
        else:
            break
    return best_x, best_val


def boundary_stats(x, d, tol=1e-7):
    on = (x <= tol) | (x >= 1.0 - tol)
    k = on.sum(axis=1)
    return {
        "points_on_boundary": int((k >= 1).sum()),
        "points_with_ge2_bound_coords": int((k >= 2).sum()),
        "points_with_all_coords_on_bound": int((k == d).sum()),
        "bound_coord_count_per_point": k.tolist(),
    }


def run_n(d, n, restarts, seed, ils_iters=0, ils_sigma=0.08):
    rng = np.random.default_rng(seed)
    C = np.array(list(itertools.combinations(range(n), d + 1)))
    fact = math.factorial(d)
    results = []
    best_val, best_x = -1.0, None
    t_start = time.time()
    for r in range(restarts):
        x0 = rng.random((n, d))
        x, v = local_solve(x0, C, d, fact)
        results.append(v)
        if v > best_val:
            best_val, best_x = v, x
    # WHY: random multistart alone found the n=9 square optimum in 1 of 300 restarts
    # (control C1), so an iterated-local-search phase from the best configuration is added
    # for the larger n. It is reported separately so its effect stays visible.
    ils_gain = 0.0
    for _ in range(ils_iters):
        kick = best_x + rng.normal(0.0, ils_sigma, size=best_x.shape)
        if rng.random() < 0.5:  # sometimes re-sample a single point entirely
            kick = best_x.copy()
            kick[rng.integers(n)] = rng.random(d)
        kick = np.clip(kick, 0.0, 1.0)
        x, v = local_solve(kick, C, d, fact)
        if v > best_val + 1e-12:
            ils_gain += v - best_val
            best_val, best_x = v, x
            results.append(v)
    elapsed = time.time() - t_start
    sorted_vals = sorted(results, reverse=True)
    top5 = sorted_vals[:5]
    spread_top5 = (top5[0] - top5[-1]) / top5[0] if top5[0] > 0 else float("nan")
    hits = sum(1 for v in results if v >= best_val * (1 - 1e-6))
    return {
        "d": d,
        "n": n,
        "restarts": restarts,
        "seed": seed,
        "best_value": best_val,
        "top5_values": top5,
        "relative_spread_top5": spread_top5,
        "hits_at_best_1e-6": hits,
        "ils_iters": ils_iters,
        "ils_gain": ils_gain,
        "all_values_sorted": sorted_vals,
        "boundary": boundary_stats(best_x, d),
        "best_coords": best_x.tolist(),
        "seconds": round(elapsed, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, required=True, choices=[2, 3])
    ap.add_argument("--nmin", type=int, required=True)
    ap.add_argument("--nmax", type=int, required=True)
    ap.add_argument("--restarts", type=int, default=40)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--ils", type=int, default=0, help="iterated-local-search perturbations")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    out = {"d": args.d, "restarts": args.restarts, "ils": args.ils, "seed": args.seed, "runs": []}
    for n in range(args.nmin, args.nmax + 1):
        r = run_n(args.d, n, args.restarts, args.seed + n, ils_iters=args.ils)
        out["runs"].append(r)
        print(
            f"d={args.d} n={n:2d} best={r['best_value']:.10f} "
            f"top5={[round(v, 8) for v in r['top5_values']]} "
            f"spread5={r['relative_spread_top5']:.4f} hits={r['hits_at_best_1e-6']}/{args.restarts} "
            f"bnd={r['boundary']['points_on_boundary']} sec={r['seconds']}",
            flush=True,
        )
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
