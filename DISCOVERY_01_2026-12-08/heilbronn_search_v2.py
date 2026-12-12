#!/usr/bin/env python3
"""Stronger search for the Heilbronn-type maximin problem (DISCOVERY-01, Revision 2).

Reuses the v1 solver and objective from heilbronn_maximin.py (not modified) and adds:
  - a second, different local path: soft-min (log-sum-exp) continuation with L-BFGS-B,
    polished afterwards by the v1 SLSQP epigraph solver;
  - boundary-biased random starts (coordinates snapped to 0/1 with probability 1/2);
  - several independent iterated-local-search chains (varied kick sizes and single-point
    re-sampling), started from distinct high-valued basins instead of one best point.

Stability is reported across chain finals and across the best basins, not only
across restarts, so the output answers "did independent chains agree?".
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time

import numpy as np
from scipy.optimize import minimize

from heilbronn_maximin import boundary_stats, dD_dX, grads_rows, local_solve, signed_dets


# WHY: a soft-min surrogate reaches a different family of local optima than the
# sign-frozen epigraph SLSQP; using both makes agreement between them evidence, not repetition.
def lse_stage(
    x0: np.ndarray,
    simplices: np.ndarray,
    d: int,
    fact: int,
    betas: tuple[float, ...] = (30.0, 100.0, 300.0, 1000.0),
) -> np.ndarray:
    n = x0.shape[0]

    def neg_softmin_and_grad(z: np.ndarray, beta: float) -> tuple[float, np.ndarray]:
        X = z.reshape(n, d)
        D, A = signed_dets(X, simplices, d)
        a = np.abs(D) / fact
        m = float(a.min())
        w = np.exp(-beta * (a - m))
        S = float(w.sum())
        softmin = m - math.log(S) / beta
        sgn = np.where(D >= 0.0, 1.0, -1.0)
        G = grads_rows(A, d)
        J = dD_dX(G, simplices, n, d)  # (m, n, d)
        coef = (w / S) * sgn / fact
        grad = np.einsum("q,qnd->nd", coef, J)
        return -softmin, -grad.ravel()

    x = x0.copy()
    for beta in betas:
        res = minimize(
            neg_softmin_and_grad,
            x.ravel(),
            args=(beta,),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, 1.0)] * (n * d),
            options={"maxiter": 500},
        )
        x = np.clip(res.x.reshape(n, d), 0.0, 1.0)
    return x


def solve_with_mode(
    x0: np.ndarray, simplices: np.ndarray, d: int, fact: int, mode: str
) -> tuple[np.ndarray, float]:
    if mode == "lse":
        x0 = lse_stage(x0, simplices, d, fact)
    return local_solve(x0, simplices, d, fact)


def boundary_biased_start(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    x = rng.random((n, d))
    snap = rng.random((n, d)) < 0.5
    x[snap] = rng.integers(0, 2, size=int(snap.sum())).astype(float)
    return x


def run_n_v2(
    d: int,
    n: int,
    seed: int,
    n_uniform_slsqp: int,
    n_uniform_lse: int,
    n_boundary_lse: int,
    n_chains: int,
    chain_iters: int,
) -> dict:
    rng = np.random.default_rng(seed)
    simplices = np.array(list(itertools.combinations(range(n), d + 1)))
    fact = math.factorial(d)
    t0 = time.time()
    solves = 0

    starts: list[dict] = []  # each: value, mode, x

    def record(x: np.ndarray, v: float, mode: str, origin: str) -> None:
        starts.append({"value": v, "mode": mode, "origin": origin, "x": x})

    for _ in range(n_uniform_slsqp):
        x, v = solve_with_mode(rng.random((n, d)), simplices, d, fact, "slsqp")
        record(x, v, "slsqp", "uniform")
        solves += 1
    for _ in range(n_uniform_lse):
        x, v = solve_with_mode(rng.random((n, d)), simplices, d, fact, "lse")
        record(x, v, "lse", "uniform")
        solves += 1
    for _ in range(n_boundary_lse):
        x, v = solve_with_mode(boundary_biased_start(rng, n, d), simplices, d, fact, "lse")
        record(x, v, "lse", "boundary")
        solves += 1

    starts.sort(key=lambda s: s["value"], reverse=True)

    # Chains start from distinct basins: skip starts whose value equals one already used.
    chain_starts: list[dict] = []
    for s in starts:
        if all(abs(s["value"] - c["value"]) > 1e-7 * max(c["value"], 1e-12) for c in chain_starts):
            chain_starts.append(s)
        if len(chain_starts) == n_chains:
            break

    chain_results: list[dict] = []
    best_x, best_v = starts[0]["x"], starts[0]["value"]
    for c_idx, cs in enumerate(chain_starts):
        cur_x, cur_v = cs["x"], cs["value"]
        gain = 0.0
        for _ in range(chain_iters):
            # WHY: kick sizes vary inside a chain so that both local refinement (small sigma)
            # and jumps between nearby basins (single-point re-sampling) are exercised.
            if rng.random() < 0.3:
                kick = cur_x.copy()
                kick[rng.integers(n)] = rng.random(d)
            else:
                sigma = float(rng.choice([0.02, 0.05, 0.10]))
                kick = cur_x + rng.normal(0.0, sigma, size=cur_x.shape)
            kick = np.clip(kick, 0.0, 1.0)
            mode = "lse" if rng.random() < 0.5 else "slsqp"
            x, v = solve_with_mode(kick, simplices, d, fact, mode)
            solves += 1
            if v > cur_v + 1e-12:
                gain += v - cur_v
                cur_x, cur_v = x, v
        chain_results.append(
            {
                "chain": c_idx,
                "start_value": cs["value"],
                "start_mode": cs["mode"],
                "final_value": cur_v,
                "ils_gain": gain,
            }
        )
        if cur_v > best_v:
            best_v, best_x = cur_v, cur_x

    finals = [c["final_value"] for c in chain_results]
    f_max = max(finals)
    spread = (f_max - min(finals)) / f_max if f_max > 0 else float("nan")
    hits = sum(1 for v in finals if v >= f_max * (1 - 1e-6))
    all_sorted = sorted((s["value"] for s in starts), reverse=True)

    return {
        "d": d,
        "n": n,
        "seed": seed,
        "best_value": best_v,
        "chain_finals_sorted": sorted(finals, reverse=True),
        "chain_spread_rel": spread,
        "chain_hits_at_best_1e-6": hits,
        "n_chains": len(chain_results),
        "chain_iters": chain_iters,
        "chains": chain_results,
        "start_values_top10": all_sorted[:10],
        "start_mode_counts": {
            "slsqp_uniform": n_uniform_slsqp,
            "lse_uniform": n_uniform_lse,
            "lse_boundary": n_boundary_lse,
        },
        "solves": solves,
        "boundary": boundary_stats(best_x, d),
        "best_coords": best_x.tolist(),
        "seconds": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, required=True, choices=[2, 3])
    ap.add_argument("--nmin", type=int, required=True)
    ap.add_argument("--nmax", type=int, required=True)
    ap.add_argument("--seed", type=int, default=777000)
    ap.add_argument("--uniform-slsqp", type=int, default=20)
    ap.add_argument("--uniform-lse", type=int, default=20)
    ap.add_argument("--boundary-lse", type=int, default=20)
    ap.add_argument("--chains", type=int, default=6)
    ap.add_argument("--chain-iters", type=int, default=120)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    out = {
        "version": "v2",
        "d": args.d,
        "seed": args.seed,
        "config": {
            "uniform_slsqp": args.uniform_slsqp,
            "uniform_lse": args.uniform_lse,
            "boundary_lse": args.boundary_lse,
            "chains": args.chains,
            "chain_iters": args.chain_iters,
        },
        "runs": [],
    }
    for n in range(args.nmin, args.nmax + 1):
        r = run_n_v2(
            args.d,
            n,
            args.seed + n,
            args.uniform_slsqp,
            args.uniform_lse,
            args.boundary_lse,
            args.chains,
            args.chain_iters,
        )
        out["runs"].append(r)
        print(
            f"v2 d={args.d} n={n:2d} best={r['best_value']:.10f} "
            f"finals={[round(v, 8) for v in r['chain_finals_sorted']]} "
            f"spread={r['chain_spread_rel']:.4f} hits={r['chain_hits_at_best_1e-6']}/{args.chains} "
            f"solves={r['solves']} sec={r['seconds']}",
            flush=True,
        )
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
