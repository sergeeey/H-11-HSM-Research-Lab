"""Print a compact summary of all stage-3 result files (no new computation).

Run: python stage3_summarize.py
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path("results_stage3")


def load(name: str):
    p = OUT / f"{name}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    q2 = load("q2_checks")
    if q2:
        print("Q2 closure exhaustive:", q2["C2_closure_exhaustive_reference"])
        c3 = q2["C3_snapshot"]
        print("Q2 snapshot (confirmatory 7001-7050):", {k: v for k, v in c3.items() if k != "rows"})
    for name in sorted(p.stem for p in OUT.glob("q2_prune_explore_*.json")):
        d = load(name)
        print(name, {k: v for k, v in d.items() if k not in ("counterexamples",)})
    q1 = load("q1_scaling")
    if q1:
        print("Q1 scaling:")
        for r in q1["rows"]:
            print("  ", r)
    q1q = load("q1_quality_k_all")
    if q1q:
        print(
            "Q1 quality k=all, pruned minus unpruned (n=17, 6001-6200):",
            q1q["diffs_pruned_minus_all"],
        )
        rows = q1q["rows"]
        mean_steps = sum(r["all"]["plan_steps"] for r in rows) / len(rows)
        print("   mean plan_steps unpruned:", round(mean_steps, 1))
    q3 = load("q3_warning_coverage")
    if q3:
        print("Q3 warning coverage:")
        for k, v in q3.items():
            print("  ", k, v)
    for fam, n in (("G1", 17), ("G1", 50), ("G2", 17), ("G2", 50)):
        d = load(f"q4_transfer_{fam}_n{n}")
        if d:
            print(f"Q4 {fam} n={n}:", d["diffs"])
    arch = load("q5_arch_search_G2")
    if arch:
        print(
            "Q5 search G2 n=50 (C2 objective):",
            {k: arch[k] for k in ("reference", "best_C2", "best_C3")},
        )
    screen = load("q5_arch_screen")
    if screen:
        print(
            "Q5 screen:",
            {k: v for k, v in screen.items() if k != "rows"},
        )
    static = load("q5_arch_static_candidate")
    if static:
        print("Q5 static candidate B:", {k: v for k, v in static.items() if k != "label"})


if __name__ == "__main__":
    main()
