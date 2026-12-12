"""Stage 4, structural pruning at scale with the FULL candidate set (k = all eligible).

For each decision of the unpruned optimizer (reference) the pruned optimizer is evaluated on the same
view. Recorded per decision:
  - whether the first chosen action differs (loss of the reference's first action),
  - whether the reference's first action is a candidate that the pruning rule removes (a lost action).
Episodes are run with the unpruned reference policy, so the downtime comparison is the reference
against the pruned policy in paired episodes (same seeds).

Also measured: wall time per decision and per episode, tracemalloc peak per episode (one episode),
plan steps.

Run: python stage4_prune_scale.py [--ns 50 200] [--episodes 40] -> results_stage4/prune_scale.json
Not confirmatory: scale and horizon are chosen for feasibility; reported as such.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import tracemalloc
from pathlib import Path

from hsm_eng.core import Metrics, Params, View, run_episode
from hsm_eng.policies import OptimizerPolicy
from hsm_eng.stage3 import gen_topology

OUT = Path("results_stage4")
OUT.mkdir(exist_ok=True)


class AuditedOptimizer(OptimizerPolicy):
    """Unpruned reference that also evaluates the pruned rule on the same view and records the gap."""

    def __init__(self) -> None:
        super().__init__(reorg=True, k=10**6, prune=False)
        self.pruned = OptimizerPolicy(reorg=True, k=10**6, prune=True)
        self.decisions = 0
        self.first_differs = 0
        self.lost_action = 0
        self.t_ref = 0.0
        self.t_pruned = 0.0

    def decide(self, view: View, m: Metrics):
        t0 = time.perf_counter()
        acts_ref, flag_ref = super().decide(view, m)
        t1 = time.perf_counter()
        m2 = Metrics()
        acts_pr, _ = self.pruned.decide(view, m2)
        t2 = time.perf_counter()
        self.t_ref += t1 - t0
        self.t_pruned += t2 - t1
        self.decisions += 1
        first_ref = next((a for a in acts_ref if a[0] == "start"), None)
        first_pr = next((a for a in acts_pr if a[0] == "start"), None)
        if first_ref != first_pr:
            self.first_differs += 1
        if first_ref is not None:
            ref_cand = first_ref[1]
            pruned_set = {a[1] for a in acts_pr if a[0] == "start"}
            if ref_cand not in pruned_set:
                self.lost_action += 1
        return acts_ref, flag_ref


def run_scale(n: int, episodes: int) -> dict:
    tops = {}
    rows = []
    t_total = time.perf_counter()
    ref_t, pr_t = [], []
    dec_total = dec_diff = dec_lost = 0
    sum_ref_dec = sum_pr_dec = 0.0
    down_ref, down_pr = [], []
    for s in range(6001, 6001 + episodes):
        topo_seed = 5001 + (s - 6001) % 50
        top = tops.get(topo_seed) or gen_topology("G1", n, topo_seed)
        tops[topo_seed] = top
        pol_ref = AuditedOptimizer()
        t0 = time.perf_counter()
        m_ref = run_episode(top, pol_ref, seed=s, horizon=60, params=Params())
        ref_t.append(time.perf_counter() - t0)
        pr = OptimizerPolicy(reorg=True, k=10**6, prune=True)
        t0 = time.perf_counter()
        m_pr = run_episode(top, pr, seed=s, horizon=60, params=Params())
        pr_t.append(time.perf_counter() - t0)
        dec_total += pol_ref.decisions
        dec_diff += pol_ref.first_differs
        dec_lost += pol_ref.lost_action
        sum_ref_dec += pol_ref.t_ref
        sum_pr_dec += pol_ref.t_pruned
        down_ref.append(m_ref.downtime)
        down_pr.append(m_pr.downtime)
        rows.append({"episode": s, "ref_down": m_ref.downtime, "pruned_down": m_pr.downtime})
    # memory: one episode, reference policy
    top = gen_topology("G1", n, 5001)
    tracemalloc.start()
    run_episode(top, AuditedOptimizer(), seed=6001, horizon=60, params=Params())
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    d = [p - r for r, p in zip(down_ref, down_pr)]
    sd = statistics.stdev(d) if len(d) > 1 else 0.0
    return {
        "n": n,
        "episodes": episodes,
        "horizon": 60,
        "decisions": dec_total,
        "first_action_differs_frac": round(dec_diff / dec_total, 4) if dec_total else None,
        "lost_reference_action_frac": round(dec_lost / dec_total, 4) if dec_total else None,
        "downtime_pruned_minus_ref_mean": round(statistics.fmean(d), 3),
        "downtime_pruned_minus_ref_ci95_naive": round(1.96 * sd / len(d) ** 0.5, 3),
        "episode_seconds_ref_median": round(statistics.median(ref_t), 3),
        "episode_seconds_pruned_median": round(statistics.median(pr_t), 3),
        "decision_seconds_ref_total": round(sum_ref_dec, 2),
        "decision_seconds_pruned_total": round(sum_pr_dec, 2),
        "peak_mem_mb_one_episode": round(peak / 1e6, 2),
        "wall_seconds_total": round(time.perf_counter() - t_total, 1),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", type=int, nargs="+", default=[50, 200])
    ap.add_argument("--episodes", type=int, default=40)
    a = ap.parse_args()
    for n in a.ns:
        r = run_scale(n, a.episodes)
        res = {
            "label": "STAGE 4 scale check; full candidate set k = all; NOT confirmatory (feasibility horizon 60)",
            "result": {k: v for k, v in r.items() if k != "rows"},
        }
        print(res["result"], flush=True)
        (OUT / f"prune_scale_n{n}.json").write_text(
            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
