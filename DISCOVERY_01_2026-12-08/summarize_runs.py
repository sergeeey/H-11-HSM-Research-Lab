#!/usr/bin/env python3
"""Summarize heilbronn_maximin.py JSON outputs (DISCOVERY-01, 2026-12-08).

Prints one table per file: n, best value, top-5 spread, hits at best, ILS gain,
boundary counts. Literature reference values are taken only from arXiv 2603.11107
(section 6, Table tab:optimal-values) and are hard-coded with their source.
"""

import json
import math
import sys

# WHY: closed forms from arXiv 2603.11107 Table tab:optimal-values (read 2026-12-08).
SQUARE_REFERENCE = {
    5: math.sqrt(3) / 9,
    6: 1 / 8,
    7: 0.083859,  # Delta_7 ~ 0.083859 (section 1.4 of the same paper)
    8: (math.sqrt(13) - 1) / 36,
    9: (9 * math.sqrt(65) - 55) / 320,
    10: 0.04654,  # Delta(P) ~ 0.04654 (table, rounded in the source)
}


def summarize(path, reference=None):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    print(f"== {path}  d={data['d']} restarts={data['restarts']} ils={data.get('ils', 0)}")
    header = f"{'n':>3} {'best':>12} {'spread5':>8} {'hits':>7} {'ils_gain':>10} {'bnd':>4} {'corners':>7}  ref"
    print(header)
    for run in data["runs"]:
        n = run["n"]
        ref = reference.get(n) if reference else None
        ref_txt = ""
        if ref is not None:
            ref_txt = f"{ref:.6f} diff={run['best_value'] - ref:+.2e}"
        b = run["boundary"]
        print(
            f"{n:>3} {run['best_value']:>12.10f} {run['relative_spread_top5']:>8.4f} "
            f"{run['hits_at_best_1e-6']:>3}/{run['restarts']:<3} {run.get('ils_gain', 0.0):>10.3e} "
            f"{b['points_on_boundary']:>4} {b['points_with_all_coords_on_bound']:>7}  {ref_txt}"
        )
    print()


if __name__ == "__main__":
    for p in sys.argv[1:]:
        ref = SQUARE_REFERENCE if "square" in p or "C1" in p else None
        summarize(p, ref)
