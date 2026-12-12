"""Stage 4, architecture at fixed components: structural service-recovery profile S_f.

Why S_f and not C_f / R1: C_f asks only whether the damage set is repairable (trap-free) and saturates
at 1.0 on the sparse G2 base (E80/E81). S_f asks a different question that can still differentiate
wirings: after all repairs that the structure allows (closure, unlimited slots and time), is the
SERVICE back up? A wiring can keep every component repairable and still leave service down because
the residual damage is in a kind that the service needs.

  S_f(top) = fraction of f-subsets X of components such that
             service_up(top, residue) where residue = largest_trap(X)  (closure theorem).

Scope: structural, no dynamics. Dynamics are tested separately (stage4_arch_sim.py).

Run: python stage4_structure.py -> results_stage4/structure_profile.json
"""

from __future__ import annotations

import json
import random
from dataclasses import replace
from itertools import combinations
from math import comb
from pathlib import Path

from hsm_eng.core import State, build_topology, service_up
from hsm_eng.stage3 import gen_topology, validate
from hsm_eng.structure import unrecoverable_residue
from hsm_eng.stage3 import _sets
from stage3_sim import kind_swap  # kind-valid input swap (same kind, same counts)

OUT = Path("results_stage4")
OUT.mkdir(exist_ok=True)
EXACT_LIMIT = 20_000  # exhaustive enumeration below this many subsets, otherwise sampling


def service_after_closure(top, Rs, Ds, X) -> bool:
    residue = unrecoverable_residue(Rs, Ds, X)
    return service_up(top, State(damaged=set(residue)))


def S_f(top, f: int, sample_seed: int = 9100) -> dict:
    Rs, Ds = _sets(top)
    total = comb(top.n, f)
    if total <= EXACT_LIMIT:
        sets = combinations(range(top.n), f)
        exact = True
        ok = n = 0
        for X in sets:
            n += 1
            ok += service_after_closure(top, Rs, Ds, frozenset(X))
    else:
        exact = False
        rng = random.Random(sample_seed + f)
        n = 4000
        ok = 0
        for _ in range(n):
            X = frozenset(rng.sample(range(top.n), f))
            ok += service_after_closure(top, Rs, Ds, X)
    return {"f": f, "subsets": n, "exact": exact, "S": round(ok / n, 4)}


TOL_F = range(1, 13)  # failure sizes used for the tolerance profile


def profile(top, fs=TOL_F) -> dict:
    return {f"S{f}": S_f(top, f) for f in fs}


def tolerance(top) -> float:
    """Mean S_f over f = 1..12: a non-saturating summary of how far service survives damage."""
    return sum(S_f(top, f)["S"] for f in TOL_F) / len(TOL_F)


def climb_S2(base, restarts: int, steps: int, seed0: int = 9200):
    """Hill-climb kind-valid swaps to maximise the tolerance profile (structural objective, not
    confirmatory). Name kept for continuity; objective is tolerance(), not S_2 alone (S_1..S_3
    saturate at 1.0 on both reference and G2 n=50, see structure_profile_first_pass.json).
    Records every restart's value so the search trajectory is auditable."""
    best = base
    best_v = tolerance(base)
    trace = []
    for r in range(restarts):
        rng = random.Random(seed0 + r)
        cur, cur_v = base, tolerance(base)
        for _ in range(steps):
            cand = kind_swap(cur, rng)
            if cand is None:
                continue
            v = tolerance(cand)
            if v >= cur_v:
                cur, cur_v = cand, v
        trace.append({"restart": r, "S2": cur_v})
        if cur_v > best_v:
            best, best_v = cur, cur_v
    validate(best)
    return best, best_v, trace


def main() -> None:
    res: dict = {}
    ref = build_topology()
    res["reference_n17"] = profile(ref)
    # E81 candidate B (static standby links), same components
    from dataclasses import replace as _r

    R = list(ref.R)
    R[3] = frozenset({4, 15})
    R[4] = frozenset({3, 16})
    B = _r(ref, R=tuple(R))
    res["candidate_B_n17"] = profile(B)
    # G2 family at n = 50: base, random kind-valid rewirings, hill-climb on S_2
    base50 = gen_topology("G2", 50, 5001)
    res["G2_n50_base"] = profile(base50)
    best50, best_v, trace = climb_S2(base50, restarts=6, steps=40)
    res["G2_n50_climb_best"] = profile(best50)
    res["G2_n50_climb_trace"] = trace
    (OUT / "structure_profile.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in res.items() if k != "G2_n50_climb_trace"},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
