"""Paired comparisons on common seeds from an episodes.csv (no new simulation).

Usage: python paired.py results_dir
Prints mean paired difference (A - B) with a 95% normal-approximation CI for each scenario and metric.
"""
import csv
import math
import statistics
import sys
from pathlib import Path

rows = list(csv.DictReader((Path(sys.argv[1]) / "episodes.csv").open(encoding="utf-8")))
PAIRS = [
    ("hsm", "runbook"),
    ("hsm", "optimizer"),
    ("hsm", "optimizer_reorg"),
    ("optimizer_reorg", "optimizer"),
    ("optimizer_hsm_order_reorg", "optimizer_reorg"),
    ("hsm", "hsm_noreorg"),
]
METRICS = ["downtime", "cost", "trap_steps", "data_loss_steps"]
for scen in sorted({r["scenario"] for r in rows}):
    for a, b in PAIRS:
        ra = {int(r["seed"]): r for r in rows if r["scenario"] == scen and r["policy"] == a}
        rb = {int(r["seed"]): r for r in rows if r["scenario"] == scen and r["policy"] == b}
        seeds = sorted(set(ra) & set(rb))
        out = []
        for k in METRICS:
            d = [float(ra[s][k]) - float(rb[s][k]) for s in seeds]
            mu = statistics.fmean(d)
            ci = 1.96 * statistics.stdev(d) / math.sqrt(len(d))
            out.append(f"{k}={mu:+.3f}±{ci:.3f}")
        print(f"{scen:13s} {a} - {b:26s} n={len(seeds)}  " + "  ".join(out))
