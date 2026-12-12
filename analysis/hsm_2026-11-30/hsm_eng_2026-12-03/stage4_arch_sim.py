"""Stage 4, dynamics of the structural candidate B under the same strong optimizer.

Candidate B = reference A with static standby links (sb1 -> rep1, sb2 -> rep2). Same components,
same p_fail, same kinds, only the input graph differs. Paired episodes: identical seeds for A and B.
Fresh seeds 7001..7200 (stage 4), not the stage-3 confirmatory seeds.

Scenarios (pre-stated before this run):
  baseline     default Params
  stress       fail_scale 2.5, shock_base 0.006, repair_slots 1 (as stage 3 Q3 stress)
  mech_fragile monitor/repair x10, backup x5 failure rates (as stage 3)
  partial_obs  detect_q 0.3 (detection less reliable)

Policies: runbook_reorg (fixed order), optimizer_all (k = all eligible, reorg), both with reorg.
Outcome: downtime and data_loss; diff = B - A (negative favours B). CI naive (single topology,
so each episode is one unit).

Run: python stage4_arch_sim.py -> results_stage4/arch_static_B.json
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import replace
from pathlib import Path

from hsm_eng.core import Params, build_topology, run_episode
from hsm_eng.policies import OptimizerPolicy, RunbookPolicy
from hsm_eng.stage3 import validate

OUT = Path("results_stage4")
OUT.mkdir(exist_ok=True)
SEEDS = range(7001, 7201)


def candidate_B():
    A = build_topology()
    R = list(A.R)
    R[3] = frozenset({4, 15})  # rep1 <- rep2, sb1
    R[4] = frozenset({3, 16})  # rep2 <- rep1, sb2
    B = replace(A, R=tuple(R))
    validate(B)
    return A, B


SCEN = {
    "baseline": Params(),
    "stress": Params(fail_scale=2.5, shock_base=0.006, repair_slots=1),
    "mech_fragile": Params(kind_scale={"monitor": 10.0, "repair": 10.0, "backup": 5.0}),
    "partial_obs": Params(detect_q=0.3),
}
POLS = {
    "runbook_reorg": lambda: RunbookPolicy(reorg=True),
    "optimizer_all": lambda: OptimizerPolicy(reorg=True, k=10**6),
}


def paired(A, B, pol_factory, params) -> dict:
    da, db, la, lb = [], [], [], []
    for s in SEEDS:
        ma = run_episode(A, pol_factory(), seed=s, horizon=200, params=params)
        mb = run_episode(B, pol_factory(), seed=s, horizon=200, params=params)
        da.append(ma.downtime)
        db.append(mb.downtime)
        la.append(ma.data_loss_steps)
        lb.append(mb.data_loss_steps)
    d = [y - x for x, y in zip(da, db)]
    dl = [y - x for x, y in zip(la, lb)]
    sd = statistics.stdev(d)
    sdl = statistics.stdev(dl)
    return {
        "downtime_A": round(statistics.fmean(da), 3),
        "downtime_B": round(statistics.fmean(db), 3),
        "downtime_B_minus_A": round(statistics.fmean(d), 3),
        "downtime_ci95_naive": round(1.96 * sd / len(d) ** 0.5, 3),
        "data_loss_B_minus_A": round(statistics.fmean(dl), 3),
        "data_loss_ci95_naive": round(1.96 * sdl / len(dl) ** 0.5, 3),
    }


def main() -> None:
    A, B = candidate_B()
    res: dict = {
        "seeds": [SEEDS.start, SEEDS.stop - 1],
        "label": "stage 4 exploratory dynamics, pre-stated scenarios",
    }
    t0 = time.perf_counter()
    for sname, params in SCEN.items():
        res[sname] = {}
        for pname, fac in POLS.items():
            res[sname][pname] = paired(A, B, fac, params)
            print(sname, pname, res[sname][pname], flush=True)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    (OUT / "arch_static_B.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
