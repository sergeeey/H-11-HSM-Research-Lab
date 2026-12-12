"""Comparison experiment: standard runbook vs strong optimizer vs HSM controllers (03.12.2026).

Same topology, same scenario parameters, same seeds for every policy (common random numbers).
Writes raw per-episode rows (CSV) and a summary (JSON) into the output directory.
Run: python -m hsm_eng.experiment --seeds 60 --start 1 --horizon 200 --out results_main
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from hsm_eng.core import Metrics, Params, build_topology, run_episode
from hsm_eng.policies import HSMPolicy, OptimizerPolicy, RunbookPolicy

WINDOW = 20  # a warning is "false" if no service outage starts within this many steps

SCENARIOS: dict[str, tuple[Params, str]] = {
    "baseline": (Params(), "default rates, 2 repair slots"),
    "stress": (
        Params(fail_scale=2.5, shock_base=0.006, repair_slots=1),
        "2.5x failure rates, double shock rate, 1 repair slot",
    ),
    "mech_fragile": (
        Params(kind_scale={"monitor": 10.0, "repair": 10.0, "backup": 5.0}),
        "monitors and repair agents 10x, backup 5x failure rate (mechanism fragility)",
    ),
}


def policy_factories() -> dict[str, object]:
    return {
        "runbook": lambda: RunbookPolicy(reorg=False),
        "runbook_reorg": lambda: RunbookPolicy(reorg=True),
        "optimizer": lambda: OptimizerPolicy(reorg=False),
        "optimizer_reorg": lambda: OptimizerPolicy(reorg=True),
        # stage 2 (protocol PROTOCOL_stage2): structural pruning (Q1) and future-recoverability bonus (Q3)
        "optimizer_pruned": lambda: OptimizerPolicy(reorg=False, prune=True),
        "optimizer_reorg_r1": lambda: OptimizerPolicy(reorg=True, r1_weight=1.0),
        "optimizer_hsm_order_reorg": lambda: OptimizerPolicy(reorg=True, ordering="hsm"),
        "hsm": lambda: HSMPolicy(reorg=True),
        "hsm_noreorg": lambda: HSMPolicy(reorg=False),
    }


LEAD_HORIZON = (
    50  # an onset counts as a lead signal if it precedes the outage by at most this many steps
)


def lead_times(m: Metrics) -> dict:
    """Early-warning lead time: for each outage start s, the gap to the most recent onset (of a
    trap, or of a kind margin reaching 0) that is <= s and within LEAD_HORIZON steps.
    Reports the number of outages with a lead and the mean lead (None-safe)."""

    def leads(onsets: list[int]) -> list[int]:
        out = []
        for s in m.outage_starts:
            prior = [o for o in onsets if o <= s and s - o <= LEAD_HORIZON]
            if prior:
                out.append(s - max(prior))
        return out

    lt = leads(m.trap_onsets)
    lm = leads(m.margin0_onsets)
    return {
        "outages_with_trap_lead": len(lt),
        "lead_trap_mean": (statistics.fmean(lt) if lt else 0.0),
        "outages_with_margin_lead": len(lm),
        "lead_margin_mean": (statistics.fmean(lm) if lm else 0.0),
    }


def episode_row(m: Metrics, link_cost: float) -> dict:
    starts = m.outage_starts
    false_warn = sum(1 for w in m.warnings if not any(w < s <= w + WINDOW for s in starts))
    n_warn = len(m.warnings)
    rec = len(m.outage_durations)
    return {
        "downtime": m.downtime,
        "outages": len(starts),
        "rto_mean": (statistics.fmean(m.outage_durations) if m.outage_durations else 0.0),
        "rto_max": (max(m.outage_durations) if m.outage_durations else 0),
        "data_loss_steps": m.data_loss_steps,
        "rpo_max": m.rpo_max,
        "data_lost_events": m.data_lost_events,
        "trap_steps": m.trap_steps,
        "recovered_outage_frac": (rec / len(starts)) if starts else 1.0,
        "mech_preserved_frac": m.mech_steps / max(1, m.steps),
        "repairs": m.repairs,
        "backup_restores": m.backup_restores,
        "links": m.links,
        "cost": m.cost(link_cost),
        "warnings": n_warn,
        "false_warning_frac": (false_warn / n_warn) if n_warn else 0.0,
        "compute_ms_per_step": 1000.0 * m.compute_s / max(1, m.steps),
        "plan_steps": m.plan_steps,
        **lead_times(m),
    }


METRIC_KEYS = [
    "downtime",
    "outages",
    "rto_mean",
    "data_loss_steps",
    "data_lost_events",
    "trap_steps",
    "recovered_outage_frac",
    "mech_preserved_frac",
    "cost",
    "false_warning_frac",
    "compute_ms_per_step",
]


def mean_ci(xs: list[float]) -> tuple[float, float]:
    if len(xs) < 2:
        return (xs[0] if xs else 0.0, 0.0)
    sd = statistics.stdev(xs)
    return statistics.fmean(xs), 1.96 * sd / math.sqrt(len(xs))


def run(seeds: list[int], horizon: int, out: Path, scenarios: list[str] | None = None) -> dict:
    top = build_topology()
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    pols = policy_factories()
    for sc_name, (params, _desc) in SCENARIOS.items():
        if scenarios and sc_name not in scenarios:
            continue
        for pname, factory in pols.items():
            for s in seeds:
                pol = factory()
                m = run_episode(top, pol, seed=s, horizon=horizon, params=params)
                row = {"scenario": sc_name, "policy": pname, "seed": s}
                row.update(episode_row(m, params.link_cost))
                rows.append(row)
    with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict = {
        "seeds": [seeds[0], seeds[-1]],
        "n": len(seeds),
        "horizon": horizon,
        "cells": {},
    }
    for sc_name in {r["scenario"] for r in rows}:
        base = {r["seed"]: r for r in rows if r["scenario"] == sc_name and r["policy"] == "runbook"}
        for pname in pols:
            pr = [r for r in rows if r["scenario"] == sc_name and r["policy"] == pname]
            cell: dict = {}
            for k in METRIC_KEYS:
                mu, ci = mean_ci([float(r[k]) for r in pr])
                cell[k] = {"mean": mu, "ci95": ci}
            diffs = {}
            for k in ("downtime", "data_loss_steps", "cost", "trap_steps"):
                d = [float(r[k]) - float(base[r["seed"]][k]) for r in pr]
                mu, ci = mean_ci(d)
                diffs[k] = {"mean_diff_vs_runbook": mu, "ci95": ci}
            cell["paired_diff_vs_runbook"] = diffs
            summary["cells"][f"{sc_name}/{pname}"] = cell
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--out", type=str, default="results_main")
    ap.add_argument("--scenario", type=str, action="append", default=None)
    args = ap.parse_args()
    seeds = list(range(args.start, args.start + args.seeds))
    summary = run(seeds, args.horizon, Path(args.out), args.scenario)
    print(f"wrote {args.out}/episodes.csv and summary.json ({len(summary['cells'])} cells)")


if __name__ == "__main__":
    main()
