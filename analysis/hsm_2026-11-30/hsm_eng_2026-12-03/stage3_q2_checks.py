"""Stage 3, Q2: closure check (exhaustive), exact snapshot optimum vs greedy, pruning safety.

Run: python stage3_q2_checks.py  -> results_stage3/q2_checks.json
Protocol: PROTOCOL_stage3 rev R1, items C2, C3 (exact solver = DP, see ERROR_LOG_stage3 E75 item 1).
"""

from __future__ import annotations

import json
import random
import time
from itertools import combinations
from pathlib import Path

from hsm_eng.core import State, build_topology, largest_trap
from hsm_eng.stage3 import (
    _sets,
    eligible_snap,
    exact_min_down,
    greedy_min_down,
    prune_keep,
)

OUT = Path("results_stage3")


def brute_repairable_final(top, X: frozenset[int], Rs, Ds) -> frozenset[int]:
    """Repair everything repairable with unlimited slots and no time: fixed point of eligibility."""
    D = set(X)
    while True:
        F = frozenset(range(top.n)) - frozenset(D)
        ready = [i for i in D if (Rs[i] & F) and (Ds[i] & F)]
        if not ready:
            return frozenset(D)
        D.discard(ready[0])  # one at a time is enough: repairs only add functional inputs


def check_closure_exhaustive(top) -> dict:
    """C2: X \\ T*(X) equals the brute-force unrepairable set for EVERY subset of the reference."""
    Rs, Ds = _sets(top)
    n = top.n
    mismatches = []
    checked = 0
    for mask in range(1 << n):
        X = frozenset(i for i in range(n) if mask >> i & 1)
        trap = largest_trap(top, State(damaged=set(X)), set(X))
        final = brute_repairable_final(top, X, Rs, Ds)
        checked += 1
        if frozenset(trap) != final:
            mismatches.append(sorted(X))
            if len(mismatches) >= 5:
                break
    return {"subsets_checked": checked, "mismatches": len(mismatches), "first": mismatches[:5]}


def random_instances(top, seeds: range) -> list[tuple[frozenset[int], int, int]]:
    out = []
    for s in seeds:
        rng = random.Random(s)
        size = rng.randint(2, 6)
        X = frozenset(rng.sample(range(top.n), size))
        slots = rng.choice([1, 2])
        out.append((X, slots, s))
    return out


def check_snapshot_optimum(top, instances, horizon: int = 15) -> dict:
    rows = []
    for X, slots, s in instances:
        t0 = time.perf_counter()
        opt, states = exact_min_down(top, X, slots, horizon)
        dt = time.perf_counter() - t0
        g = {k: greedy_min_down(top, X, slots, horizon, k) for k in ("unblock", "runbook", "mech")}
        # pruning safety: restrict candidates by prune_keep at every reachable state
        pr, _ = exact_min_down(
            top, X, slots, horizon, allowed=lambda tp, D, i: prune_keep(tp, D, i)
        )
        # how many candidates the rule removes at the opening state
        Rs, Ds = _sets(top)
        elig0 = eligible_snap(Rs, Ds, top.n, X, ())
        dropped0 = [i for i in elig0 if not prune_keep(top, X, i)]
        rows.append(
            {
                "seed": s,
                "damaged": sorted(X),
                "slots": slots,
                "opt": opt,
                "greedy_unblock": g["unblock"],
                "greedy_runbook": g["runbook"],
                "greedy_mech": g["mech"],
                "prune_opt": pr,
                "prune_changes_opt": pr != opt,
                "eligible_open": len(elig0),
                "pruned_open": len(dropped0),
                "dp_states": states,
                "dp_seconds": round(dt, 3),
            }
        )
    return {
        "n_instances": len(rows),
        "gap_greedy_unblock_mean": sum(r["greedy_unblock"] - r["opt"] for r in rows) / len(rows),
        "frac_greedy_unblock_suboptimal": sum(r["greedy_unblock"] > r["opt"] for r in rows)
        / len(rows),
        "frac_greedy_runbook_suboptimal": sum(r["greedy_runbook"] > r["opt"] for r in rows)
        / len(rows),
        "frac_greedy_mech_suboptimal": sum(r["greedy_mech"] > r["opt"] for r in rows) / len(rows),
        "frac_prune_changes_opt": sum(r["prune_changes_opt"] for r in rows) / len(rows),
        "instances_with_pruned_open": sum(1 for r in rows if r["pruned_open"] > 0),
        "rows": rows,
    }


def main() -> None:
    """Default: confirmatory snapshots 7001..7050 (protocol). With `explore A B`: exploratory search
    for counterexamples to pruning safety on seeds A..B-1 (NOT confirmatory; written separately)."""
    import sys

    OUT.mkdir(exist_ok=True)
    top = build_topology()
    if len(sys.argv) == 4 and sys.argv[1] == "explore":
        a, b = int(sys.argv[2]), int(sys.argv[3])
        inst = random_instances(top, range(a, b))
        summary = check_snapshot_optimum(top, inst)
        rows = summary.pop("rows")
        bad = [r for r in rows if r["prune_changes_opt"]]
        out = {
            "label": "EXPLORATORY (not confirmatory)",
            "seeds": [a, b],
            **summary,
            "counterexamples": bad[:10],
        }
        (OUT / f"q2_prune_explore_{a}_{b}.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            json.dumps({k: v for k, v in out.items() if k != "counterexamples"}, indent=2),
            flush=True,
        )
        return
    res: dict = {}
    t0 = time.perf_counter()
    res["C2_closure_exhaustive_reference"] = check_closure_exhaustive(top)
    res["C2_seconds"] = round(time.perf_counter() - t0, 1)
    print("C2 done", res["C2_closure_exhaustive_reference"]["mismatches"], flush=True)
    inst = random_instances(top, range(7001, 7051))
    res["C3_snapshot"] = check_snapshot_optimum(top, inst)
    summary = {k: v for k, v in res["C3_snapshot"].items() if k != "rows"}
    res["C3_snapshot"] = {**summary, "rows": res["C3_snapshot"]["rows"]}
    (OUT / "q2_checks.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
