"""Pooled paired comparisons over several seed blocks (no new simulation).

Usage: python pooled_paired.py dir1 dir2 ...
Seeds must not repeat across blocks (checked). For each scenario and pair A - B it prints the mean
paired difference, its standard error, the 95% normal CI, and the MDE at alpha=0.05, power=0.8
(MDE = (z_{0.975} + z_{0.8}) * SE, the minimal effect detectable with this n at the observed spread).
"""

import csv
import math
import statistics
import sys
from pathlib import Path

Z_A, Z_P = 1.959963984540054, 0.8416212335729143
PAIRS = [
    ("hsm", "runbook"),
    ("hsm", "optimizer_reorg"),
    ("optimizer_reorg", "optimizer"),
    ("optimizer_hsm_order_reorg", "optimizer_reorg"),
    ("runbook_reorg", "runbook"),
    ("runbook_reorg", "optimizer_reorg"),
    ("optimizer", "runbook"),
    ("hsm", "runbook_reorg"),
    ("hsm", "hsm_noreorg"),
]
METRICS = ["downtime", "data_loss_steps", "cost", "trap_steps"]


def load(dirs: list[str]) -> list[dict]:
    rows: list[dict] = []
    seen: set[tuple[str, int]] = set()
    for d in dirs:
        for r in csv.DictReader((Path(d) / "episodes.csv").open(encoding="utf-8")):
            key = (r["scenario"] + "|" + r["policy"], int(r["seed"]))
            if r["policy"] == "runbook":
                if (r["scenario"], int(r["seed"])) in seen:
                    raise SystemExit(f"duplicate seed {r['seed']} in scenario {r['scenario']}")
                seen.add((r["scenario"], int(r["seed"])))
            rows.append(r)
    return rows


def main() -> None:
    rows = load(sys.argv[1:])
    blocks = {}
    for scen in sorted({r["scenario"] for r in rows}):
        for a, b in PAIRS:
            ra = {int(r["seed"]): r for r in rows if r["scenario"] == scen and r["policy"] == a}
            rb = {int(r["seed"]): r for r in rows if r["scenario"] == scen and r["policy"] == b}
            seeds = sorted(set(ra) & set(rb))
            if not seeds:
                continue
            parts = []
            for k in METRICS:
                d = [float(ra[s][k]) - float(rb[s][k]) for s in seeds]
                mu = statistics.fmean(d)
                se = statistics.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else 0.0
                mde = (Z_A + Z_P) * se
                parts.append(f"{k}: {mu:+.2f} (SE {se:.2f}, CI ±{Z_A * se:.2f}, MDE {mde:.2f})")
            print(f"[{scen}] {a} - {b}  n={len(seeds)}")
            for p in parts:
                print("    " + p)


if __name__ == "__main__":
    main()
