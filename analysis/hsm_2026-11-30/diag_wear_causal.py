"""Causal check of diagnosis-wear mechanism on scalar reward V (protocol 2026-12-10).

Imports diag_wear_model without editing it; overrides only its module-level parameters
(d0, eta, rho). Exhaustive over all 2**18 closed-loop policies for each parameter set.

Question (in-model intervention): does forced diagnosis (class FORCED) lower the maximal
scalar reward below the no-diagnosis value V_NONE, and does this need the wear channel eta > 0?
Frozen criteria: see PROTOCOL_diag_wear_causal_2026-12-10.md.
"""

from __future__ import annotations

import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import diag_wear_model as m  # noqa: E402

# WHY: tolerance for "strictly reduced": floating sums can differ at 1e-12 level.
TOL_POS: float = 1e-6
TOL_ZERO: float = 1e-9
ANALYTIC_TOL: float = 1e-9


def analytic_v_none(d0: float) -> float:
    # With no diagnosis k stays 0, so each step degrades with probability d0.
    return sum((1.0 - d0) ** t for t in range(1, m.T + 1))


def run_set(d0: float, eta: float, rho: float) -> dict[str, float]:
    m.d0, m.eta, m.rho = d0, eta, rho
    n: int = len(m.KEYS)
    forced_idx: list[int] = [m.IDX[(0, h, k)] for h in (0, 1) for k in range(m.K + 1)]
    v_none: float = m.evaluate(tuple(0 for _ in range(n)))[0]
    best_forced: float = float("-inf")
    best_all: float = float("-inf")
    for bits in itertools.product((0, 1), repeat=n):
        v, _ = m.evaluate(bits)
        if v > best_all:
            best_all = v
        if all(bits[i] == 1 for i in forced_idx) and v > best_forced:
            best_forced = v
    return {
        "v_none": v_none,
        "v_none_analytic": analytic_v_none(d0),
        "best_forced": best_forced,
        "best_all": best_all,
        "reduction": v_none - best_forced,
    }


def main() -> None:
    print(f"policies per set: {2 ** len(m.KEYS)} (T={m.T}, K={m.K})")
    base = (0.2, 0.1, 0.8)
    dose = [(0.2, e, 0.8) for e in (0.0, 0.05, 0.1, 0.2)]
    robust = [(d, 0.1, r) for d in (0.1, 0.2, 0.3) for r in (0.5, 0.8) if (d, 0.1, r) != base]
    sets = [base] + [s for s in dose if s != base] + robust
    results: dict[tuple[float, float, float], dict[str, float]] = {}
    header = f"{'d0':>5} {'eta':>6} {'rho':>5} {'V_NONE':>10} {'V_NONE_an':>10} {'maxV_FORCED':>12} {'maxV_all':>10} {'D=NONE-FORCED':>14}"
    print(header)
    for s in sets:
        r = run_set(*s)
        results[s] = r
        print(
            f"{s[0]:>5.2f} {s[1]:>6.2f} {s[2]:>5.2f} {r['v_none']:>10.6f} {r['v_none_analytic']:>10.6f} "
            f"{r['best_forced']:>12.6f} {r['best_all']:>10.6f} {r['reduction']:>14.6f}"
        )

    errors = [
        s for s, r in results.items() if abs(r["v_none"] - r["v_none_analytic"]) > ANALYTIC_TOL
    ]
    print(f"\nERROR CHECK (V_NONE vs analytic): mismatches = {len(errors)}")

    d_base = results[base]["reduction"]
    d_eta0 = results[(0.2, 0.0, 0.8)]["reduction"]
    dose_sorted = sorted((s[1], results[s]["reduction"]) for s in dose)
    monotone = all(b[1] >= a[1] - TOL_ZERO for a, b in zip(dose_sorted, dose_sorted[1:]))
    # WHY: the 6 eta=0.1 sets are the 5 entries of `robust` plus the baseline itself.
    robust_pos = sum(1 for s in robust if results[s]["reduction"] > TOL_POS) + (
        1 if d_base > TOL_POS else 0
    )
    print(f"(a) D(base) > {TOL_POS}: {d_base > TOL_POS}  (D={d_base:.6f})")
    print(f"(b) D(eta=0) <= {TOL_ZERO}: {d_eta0 <= TOL_ZERO}  (D={d_eta0:.6f})")
    print(f"(c) D non-decreasing in eta: {monotone}  (points={dose_sorted})")
    print(f"(d) robustness: D>{TOL_POS} on eta=0.1 sets: {robust_pos} of 6 (incl. base)")


if __name__ == "__main__":
    main()
