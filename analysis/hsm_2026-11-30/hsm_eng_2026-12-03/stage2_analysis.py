"""Stage-2 paired contrasts (Q1-Q3) with MDE, plus plan cost and lead-time summaries. No new simulation.

Usage: python stage2_analysis.py results_dir
"""
import csv
import math
import statistics
import sys
from pathlib import Path

ZA, ZP = 1.959963984540054, 0.8416212335729143
rows = list(csv.DictReader((Path(sys.argv[1]) / "episodes.csv").open(encoding="utf-8")))
CONTRASTS = [
    ("Q1", "optimizer_pruned", "optimizer"),
    ("Q3", "optimizer_reorg_r1", "optimizer_reorg"),
    ("ref", "optimizer_reorg", "optimizer"),
    ("ref", "hsm", "optimizer_reorg"),
]
METRICS = ["downtime", "data_loss_steps", "cost", "plan_steps"]


def pair(scen, a, b, k):
    ra = {int(r["seed"]): r for r in rows if r["scenario"] == scen and r["policy"] == a}
    rb = {int(r["seed"]): r for r in rows if r["scenario"] == scen and r["policy"] == b}
    seeds = sorted(set(ra) & set(rb))
    d = [float(ra[s][k]) - float(rb[s][k]) for s in seeds]
    mu = statistics.fmean(d)
    se = statistics.stdev(d) / math.sqrt(len(d))
    return mu, se, (ZA + ZP) * se, len(d)


for scen in sorted({r["scenario"] for r in rows}):
    for tag, a, b in CONTRASTS:
        out = []
        for k in METRICS:
            mu, se, mde, n = pair(scen, a, b, k)
            out.append(f"{k} {mu:+.2f}±{ZA*se:.2f} (MDE {mde:.2f})")
        print(f"[{tag}] {scen:13s} {a} - {b} n={n}: " + "; ".join(out))

print("\nLead times (mean over episodes with a defined lead; episodes with lead count):")
for scen in sorted({r["scenario"] for r in rows}):
    for pol in ["runbook", "optimizer", "optimizer_reorg", "hsm", "optimizer_pruned", "optimizer_reorg_r1"]:
        rr = [r for r in rows if r["scenario"] == scen and r["policy"] == pol]
        lt = [float(r["lead_trap_mean"]) for r in rr if int(r["outages_with_trap_lead"]) > 0]
        lm = [float(r["lead_margin_mean"]) for r in rr if int(r["outages_with_margin_lead"]) > 0]
        ntl = sum(int(r["outages_with_trap_lead"]) for r in rr)
        nml = sum(int(r["outages_with_margin_lead"]) for r in rr)
        no = sum(int(r["outages"]) for r in rr)
        mt = f"{statistics.fmean(lt):.1f}" if lt else "-"
        mm = f"{statistics.fmean(lm):.1f}" if lm else "-"
        print(f"  {scen:13s} {pol:20s} outages={no:4d} trap-lead={ntl:4d} (mean {mt})  margin-lead={nml:4d} (mean {mm})")

print("\nMean planning rollout steps per episode (search cost):")
for scen in sorted({r["scenario"] for r in rows}):
    for pol in ["optimizer", "optimizer_pruned", "optimizer_reorg", "optimizer_reorg_r1", "hsm"]:
        rr = [float(r["plan_steps"]) for r in rows if r["scenario"] == scen and r["policy"] == pol]
        print(f"  {scen:13s} {pol:20s} {statistics.fmean(rr):9.1f}")
