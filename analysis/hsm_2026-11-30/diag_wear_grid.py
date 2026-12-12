"""Grid check of the strict-shrinkage counterexample in the diagnosis-wear model (05.12.2026).

Protocol: PROTOCOL_diag_wear_grid_2026-12-05.md (fixed before this run).
Imports the model from diag_wear_model without changing it. T = 3, K = 2, exhaustive over 2^18 policies.
"""

import itertools
from typing import Iterable

import diag_wear_model as m

D0_GRID: tuple[float, ...] = (0.1, 0.2, 0.3)
ETA_GRID: tuple[float, ...] = (0.05, 0.1, 0.2)
RHO_GRID: tuple[float, ...] = (0.5, 0.8)

Point = tuple[float, float]


def classes_for(d0: float, eta: float, rho: float) -> tuple[list[Point], list[Point], list[Point]]:
    """Return (NONE, FORCED, OPTIONAL) point lists for one parameter set."""
    m.d0, m.eta, m.rho = d0, eta, rho
    forced_mask = [m.IDX[(0, h, k)] for h in (0, 1) for k in range(m.K + 1)]
    none_pts: list[Point] = []
    forced_pts: list[Point] = []
    opt_pts: list[Point] = []
    for bits in itertools.product((0, 1), repeat=len(m.KEYS)):
        v, r = m.evaluate(bits)
        pt = (round(v, 12), round(r, 12))
        opt_pts.append(pt)
        if not any(bits):
            none_pts.append(pt)
        if all(bits[i] == 1 for i in forced_mask):
            forced_pts.append(pt)
    return none_pts, forced_pts, opt_pts


def run_grid() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for d0, eta, rho in itertools.product(D0_GRID, ETA_GRID, RHO_GRID):
        none_pts, forced_pts, opt_pts = classes_for(d0, eta, rho)
        forced_set: set[Point] = set(forced_pts)
        opt_set: set[Point] = set(opt_pts)
        none_undom = sorted({p for p in none_pts if not m.dominated_by(p, forced_set)})
        forced_undom_by_opt = sorted({p for p in forced_pts if not m.dominated_by(p, opt_set)})
        rows.append(
            {
                "d0": d0,
                "eta": eta,
                "rho": rho,
                "none_not_dominated_by_forced": len(none_undom),
                "example": none_undom[0] if none_undom else None,
                "nesting_violations": len(forced_undom_by_opt),
            }
        )
    return rows


def summarize(rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    shrink = [r for r in rows if int(r["none_not_dominated_by_forced"]) >= 1]  # type: ignore[arg-type]
    nest = [r for r in rows if int(r["nesting_violations"]) > 0]  # type: ignore[arg-type]
    print(f"sets: {len(rows)}")
    for r in rows:
        print(
            f"d0={r['d0']} eta={r['eta']} rho={r['rho']}: "
            f"NONE-not-dominated={r['none_not_dominated_by_forced']} "
            f"example={r['example']} nesting_violations={r['nesting_violations']}"
        )
    print(f"shrinkage present on {len(shrink)}/{len(rows)} sets")
    print(f"nesting violations on {len(nest)} sets (expected 0)")


if __name__ == "__main__":
    summarize(run_grid())
