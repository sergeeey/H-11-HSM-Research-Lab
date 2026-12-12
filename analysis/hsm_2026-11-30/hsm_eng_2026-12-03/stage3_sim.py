"""Stage 3 simulation experiments: Q1 scaling, Q3 warning coverage, Q4 transfer, Q5 wiring.

Usage:
  python stage3_sim.py scale
  python stage3_sim.py warning
  python stage3_sim.py transfer --family G1 --n 17
  python stage3_sim.py arch_search
  python stage3_sim.py arch_screen
Outputs go to results_stage3/<name>.json. Protocol: PROTOCOL_stage3 rev R1 (C1, C3-C6 of Q1-Q5).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from dataclasses import replace
from itertools import combinations
from pathlib import Path

from hsm_eng.core import Metrics, Params, State, View, build_topology, largest_trap, run_episode
from hsm_eng.experiment import LEAD_HORIZON
from hsm_eng.policies import HSMPolicy, OptimizerPolicy, RunbookPolicy
from hsm_eng.stage3 import gen_topology, topology_hash, validate

OUT = Path("results_stage3")
OUT.mkdir(exist_ok=True)
CONF_SEEDS = range(6001, 6201)  # confirmatory episodes (protocol section 5/9)
ARCH_FAMILY = "G2"  # the reference (G1 at n=17) has an empty kind-valid swap space; see ERROR_LOG


def _save(name: str, obj) -> None:
    (OUT / f"{name}.json").write_text(
        json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _median_time(fn, reps: int = 5) -> float:
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


# ---------------- Q1: scaling ----------------


def cmd_scale() -> None:
    rows = []
    for n in (17, 50, 200, 1000):
        top = gen_topology("G1", n, 5001)
        frac = 0.2 if n <= 50 else 0.02
        rng = random.Random(7001)
        k = max(2, int(frac * n))
        damaged = set(rng.sample(range(top.n), k))
        st = State(damaged=set(damaged), known=set(damaged))
        t_trap = _median_time(lambda: largest_trap(top, State(damaged=set(damaged)), set(damaged)))
        row = {
            "n": top.n,
            "damaged": k,
            "damage_frac": frac,
            "trap_check_ms": round(1000 * t_trap, 3),
        }
        for prune in (False, True):
            pol = OptimizerPolicy(reorg=True, k=10**6, prune=prune)
            m = Metrics()
            t0 = time.perf_counter()
            pol.decide(View(top, st, Params()), m)
            dt = time.perf_counter() - t0
            row[f"decision_s_prune_{prune}"] = round(dt, 3)
            row[f"plan_steps_prune_{prune}"] = m.plan_steps
        rows.append(row)
        print(row, flush=True)
    _save("q1_scaling", {"rows": rows, "note": "k=all eligible; single decision per setting"})


# ---------------- Q3: early-warning coverage (measurement) ----------------


def cmd_warning() -> None:
    """Per-outage coverage of two signals, weighted by outage duration (protocol C4)."""
    top = build_topology()
    out: dict = {}
    scen = {
        "baseline": Params(),
        "mech_fragile": Params(kind_scale={"monitor": 10.0, "repair": 10.0, "backup": 5.0}),
        "stress": Params(fail_scale=2.5, shock_base=0.006, repair_slots=1),
    }
    for name, params in scen.items():
        n_ep = 400 if name == "stress" else 200  # R1 item 6: stress at 400 episodes
        seeds = range(6001, 6001 + n_ep)
        tot_dur = cov_t = cov_m = 0
        n_out = n_out_cov_t = n_out_cov_m = 0
        n_trap_on = n_trap_false = 0
        lead_t, lead_m = [], []
        for s in seeds:
            m = run_episode(top, OptimizerPolicy(reorg=True), seed=s, horizon=200, params=params)
            durs = m.outage_durations
            starts = m.outage_starts[: len(durs)]  # last unfinished outage excluded
            for st_, d in zip(starts, durs):
                tot_dur += d
                n_out += 1
                tlead = [o for o in m.trap_onsets if st_ - LEAD_HORIZON <= o <= st_]
                mlead = [o for o in m.margin0_onsets if st_ - LEAD_HORIZON <= o <= st_]
                if tlead:
                    cov_t += d
                    n_out_cov_t += 1
                    lead_t.append(st_ - max(tlead))
                if mlead:
                    cov_m += d
                    n_out_cov_m += 1
                    lead_m.append(st_ - max(mlead))
            for o in m.trap_onsets:
                n_trap_on += 1
                if not any(o < s2 <= o + LEAD_HORIZON for s2 in m.outage_starts):
                    n_trap_false += 1
        out[name] = {
            "episodes": n_ep,
            "outages_finished": n_out,
            "weighted_cov_trap": round(cov_t / tot_dur, 4) if tot_dur else None,
            "weighted_cov_margin": round(cov_m / tot_dur, 4) if tot_dur else None,
            "count_cov_trap": round(n_out_cov_t / n_out, 4) if n_out else None,
            "count_cov_margin": round(n_out_cov_m / n_out, 4) if n_out else None,
            "lead_trap_mean": round(statistics.fmean(lead_t), 2) if lead_t else None,
            "lead_margin_mean": round(statistics.fmean(lead_m), 2) if lead_m else None,
            "trap_onsets": n_trap_on,
            "trap_onsets_without_outage_in_50": n_trap_false,
            "trap_false_frac": round(n_trap_false / n_trap_on, 4) if n_trap_on else None,
        }
        print(name, out[name], flush=True)
    _save("q3_warning_coverage", out)


# ---------------- Q4: transfer to independent topologies ----------------

TRANSFER_POLICIES = {
    "runbook_reorg": lambda: RunbookPolicy(reorg=True),
    "optimizer_reorg": lambda: OptimizerPolicy(reorg=True),
    "hsm": lambda: HSMPolicy(reorg=True),
}


def cmd_transfer(family: str, n: int) -> None:
    """Topologies seeds 5001..5050; each topology gets 4 confirmatory episodes (6001..6200 total)."""
    rows = []
    t0 = time.perf_counter()
    for k, s in enumerate(CONF_SEEDS):
        topo_seed = 5001 + (k % 50)
        top = gen_topology(family, n, topo_seed)
        params = Params()
        rec = {"episode": s, "topo_seed": topo_seed, "hash": topology_hash(top)}
        for name, fac in TRANSFER_POLICIES.items():
            m = run_episode(top, fac(), seed=s, horizon=200, params=params)
            rec[name] = {
                "downtime": m.downtime,
                "data_loss": m.data_loss_steps,
                "cost": m.cost(params.link_cost),
            }
        rows.append(rec)
        if k % 20 == 0:
            print(k, round(time.perf_counter() - t0, 1), flush=True)
    diffs = {}
    for name in ("runbook_reorg", "hsm"):
        for metric in ("downtime", "data_loss", "cost"):
            d = [r[name][metric] - r["optimizer_reorg"][metric] for r in rows]
            mu = statistics.fmean(d)
            sd = statistics.stdev(d) if len(d) > 1 else 0.0
            diffs[f"{name}-optimizer_reorg:{metric}"] = {
                "mean": round(mu, 3),
                "ci95": round(1.96 * sd / len(d) ** 0.5, 3),
            }
    _save(f"q4_transfer_{family}_n{n}", {"family": family, "n": n, "diffs": diffs, "rows": rows})
    print(json.dumps(diffs, indent=2), flush=True)


# ---------------- Q5: architecture at fixed resources ----------------


def C_f(top, f: int) -> float:
    total = ok = 0
    for size in range(0, f + 1):
        for X in combinations(range(top.n), size):
            total += 1
            if not largest_trap(top, State(damaged=set(X)), set(X)):
                ok += 1
    return ok / total


def kind_swap(top, rng: random.Random):
    """One kind-valid input swap: replace one R- or D-input of a component by another component of the
    SAME kind (no new kinds, same input count). Returns a new Topology or None."""
    i = rng.randrange(top.n)
    role = rng.choice(["R", "D"])
    inputs = sorted(top.R[i] if role == "R" else top.D[i])
    if not inputs:
        return None
    j = rng.choice(inputs)
    pool = [k for k in top.of_kind(top.comps[j].kind) if k != i and k not in inputs]
    if not pool:
        return None
    k = rng.choice(pool)
    R = list(top.R)
    D = list(top.D)
    target = set(R[i] if role == "R" else D[i])
    target.discard(j)
    target.add(k)
    if role == "R":
        R[i] = frozenset(target)
    else:
        D[i] = frozenset(target)
    return replace(top, R=tuple(R), D=tuple(D))


def cmd_arch_search() -> None:
    """Hill-climb over kind-valid rewirings (search seeds 5201..5210; not confirmatory).

    POST-HOC OBJECTIVE CHANGE (ERROR_LOG_stage3 E80): the first run maximised C_3 and found it
    saturated at 1.0 on the G2 base (no unrecoverable 3-failure set), so the objective is C_2 here.
    """
    base = gen_topology(ARCH_FAMILY, 50, 5001)  # G2: kind-valid rewiring space is non-empty
    ref = {"C2": C_f(base, 2), "C3": C_f(base, 3)}
    best_overall = (ref["C2"], base)
    log = []
    for restart in range(5201, 5211):
        rng = random.Random(restart)
        cur = base
        cur_val = C_f(cur, 2)
        for _ in range(60):
            cand = kind_swap(cur, rng)
            if cand is None:
                continue
            v = C_f(cand, 2)
            if v >= cur_val:
                cur, cur_val = cand, v
        log.append({"restart": restart, "C2": round(cur_val, 4)})
        if cur_val > best_overall[0]:
            best_overall = (cur_val, cur)
        print(log[-1], flush=True)
    best = best_overall[1]
    validate(best)
    res = {
        "reference": ref,
        "best_C2": round(C_f(best, 2), 4),
        "best_C3": round(best_overall[0], 4),
        "restarts": log,
        "best_R": [sorted(r) for r in best.R],
        "best_D": [sorted(d) for d in best.D],
    }
    _save(f"q5_arch_search_{ARCH_FAMILY}", res)
    # store the best wiring for the screen
    import pickle

    with open(OUT / f"q5_best_topology_{ARCH_FAMILY}.pkl", "wb") as fh:
        pickle.dump(best, fh)
    print(
        json.dumps({k: v for k, v in res.items() if k.startswith("best") or k == "reference"}),
        flush=True,
    )


def cmd_arch_screen() -> None:
    """Screen: reference, the hill-climb best, and 100 random kind-valid rewirings. Outcome:
    mean downtime of runbook_reorg on confirmatory seeds 6001..6100 (protocol C6 deviation E75.3)."""
    import pickle

    base = gen_topology(ARCH_FAMILY, 50, 5001)
    with open(OUT / f"q5_best_topology_{ARCH_FAMILY}.pkl", "rb") as fh:
        best = pickle.load(fh)
    cands = [("reference", base), ("search_best", best)]
    rng = random.Random(5301)
    for r in range(100):
        t = base
        for _ in range(8):
            t2 = kind_swap(t, rng)
            if t2 is not None:
                t = t2
        cands.append((f"rand{r}", t))
    seeds = range(6001, 6101)
    rows = []
    for name, top in cands:
        v2, v3 = C_f(top, 2), C_f(top, 3)
        downs = []
        for s in seeds:
            m = run_episode(top, RunbookPolicy(reorg=True), seed=s, horizon=200, params=Params())
            downs.append(m.downtime)
        rows.append(
            {
                "name": name,
                "C2": round(v2, 4),
                "C3": round(v3, 4),
                "mean_downtime": round(statistics.fmean(downs), 3),
            }
        )
        if name in ("reference", "search_best") or len(rows) % 20 == 0:
            print(rows[-1], flush=True)
    res: dict = {"rows": rows}
    for key in ("C2", "C3"):
        xs = [r[key] for r in rows[2:]]
        ys = [r["mean_downtime"] for r in rows[2:]]
        rho = _spearman(xs, ys)
        boot = []
        rr = random.Random(9001)
        idx = list(range(len(xs)))
        for _ in range(2000):
            samp = [rr.choice(idx) for _ in idx]
            boot.append(_spearman([xs[i] for i in samp], [ys[i] for i in samp]))
        boot.sort()
        res[f"spearman_{key}_vs_downtime_random"] = round(rho, 4)
        res[f"spearman_{key}_ci95"] = [round(boot[50], 4), round(boot[1949], 4)]
        res[f"{key}_range_random"] = [min(xs), max(xs)]
    _save("q5_arch_screen", res)
    print({k: v for k, v in res.items() if k != "rows"}, flush=True)


def _spearman(xs: list[float], ys: list[float]) -> float:
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = float(pos)
        return r

    rx, ry = rank(xs), rank(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def cmd_transfer_kall(family: str, n: int) -> None:
    """E82 control: optimizer with ALL eligible candidates (k = 10**6) against hsm, same topology
    schedule as cmd_transfer (topology seeds 5001..5050, 4 episodes each)."""
    rows = []
    t0 = time.perf_counter()
    for k, s in enumerate(CONF_SEEDS):
        top = gen_topology(family, n, 5001 + (k % 50))
        params = Params()
        ro = run_episode(
            top, OptimizerPolicy(reorg=True, k=10**6), seed=s, horizon=200, params=params
        )
        rh = run_episode(top, HSMPolicy(reorg=True), seed=s, horizon=200, params=params)
        rows.append(
            {
                "episode": s,
                "optimizer_all": {"downtime": ro.downtime, "cost": ro.cost(params.link_cost)},
                "hsm": {"downtime": rh.downtime, "cost": rh.cost(params.link_cost)},
            }
        )
        if k % 20 == 0:
            print(k, round(time.perf_counter() - t0, 1), flush=True)
    d = [r["hsm"]["downtime"] - r["optimizer_all"]["downtime"] for r in rows]
    sd = statistics.stdev(d)
    res = {
        "family": family,
        "n": n,
        "hsm_minus_optimizer_all_downtime": {
            "mean": round(statistics.fmean(d), 3),
            "ci95": round(1.96 * sd / len(d) ** 0.5, 3),
        },
        "rows": rows,
    }
    _save(f"q4_kall_control_{family}_n{n}", res)
    print({k: v for k, v in res.items() if k != "rows"}, flush=True)


def cmd_arch_static() -> None:
    """E81 candidate B: standby sb1/sb2 as static repair-inputs of repair agents rep1/rep2
    (same components, same p_fail; only the input graph changes). A = reference."""
    from hsm_eng.core import build_topology as _bt

    A = _bt()
    R = list(A.R)
    R[3] = frozenset({4, 15})  # rep1 <- rep2, sb1
    R[4] = frozenset({3, 16})  # rep2 <- rep1, sb2
    B = replace(A, R=tuple(R))
    validate(B)
    res: dict = {
        "C2": {"A": round(C_f(A, 2), 4), "B": round(C_f(B, 2), 4)},
        "C3": {"A": round(C_f(A, 3), 4), "B": round(C_f(B, 3), 4)},
        "label": "E81 candidate, post-hoc by origin; not a confirmatory search result",
    }
    scen = {
        "baseline": Params(),
        "mech_fragile": Params(kind_scale={"monitor": 10.0, "repair": 10.0, "backup": 5.0}),
    }
    pols = {
        "runbook": lambda: RunbookPolicy(reorg=False),
        "runbook_reorg": lambda: RunbookPolicy(reorg=True),
        "optimizer_reorg": lambda: OptimizerPolicy(reorg=True),
    }
    for sname, params in scen.items():
        res[sname] = {}
        for pname, fac in pols.items():
            da, db_ = [], []
            for s in CONF_SEEDS:
                ma = run_episode(A, fac(), seed=s, horizon=200, params=params)
                mb = run_episode(B, fac(), seed=s, horizon=200, params=params)
                da.append(ma.downtime)
                db_.append(mb.downtime)
            d = [y - x for x, y in zip(da, db_)]
            sd = statistics.stdev(d)
            res[sname][pname] = {
                "mean_downtime_A": round(statistics.fmean(da), 3),
                "mean_downtime_B": round(statistics.fmean(db_), 3),
                "diff_B_minus_A": round(statistics.fmean(d), 3),
                "ci95": round(1.96 * sd / len(d) ** 0.5, 3),
            }
            print(sname, pname, res[sname][pname], flush=True)
    _save("q5_arch_static_candidate", res)


def cmd_quality() -> None:
    """Q1 quality at equal candidate set (R1 item 3): optimizer with k = all eligible, with and
    without the structural pruning rule, on the reference topology, confirmatory seeds 6001..6200."""
    top = build_topology()
    rows = []
    for s in CONF_SEEDS:
        rec = {"seed": s}
        for name, prune in (("all", False), ("all_pruned", True)):
            m = run_episode(
                top,
                OptimizerPolicy(reorg=True, k=10**6, prune=prune),
                seed=s,
                horizon=200,
                params=Params(),
            )
            rec[name] = {
                "downtime": m.downtime,
                "data_loss": m.data_loss_steps,
                "plan_steps": m.plan_steps,
                "cost": m.cost(3.0),
            }
        rows.append(rec)
    diffs = {}
    for metric in ("downtime", "data_loss", "cost", "plan_steps"):
        d = [r["all_pruned"][metric] - r["all"][metric] for r in rows]
        sd = statistics.stdev(d)
        diffs[metric] = {
            "mean": round(statistics.fmean(d), 3),
            "ci95": round(1.96 * sd / len(d) ** 0.5, 3),
        }
    _save("q1_quality_k_all", {"diffs_pruned_minus_all": diffs, "rows": rows})
    print(json.dumps(diffs, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "cmd",
        choices=[
            "scale",
            "warning",
            "transfer",
            "arch_search",
            "arch_screen",
            "quality",
            "arch_static",
            "transfer_kall",
        ],
    )
    ap.add_argument("--family", default="G1")
    ap.add_argument("--n", type=int, default=17)
    a = ap.parse_args()
    if a.cmd == "scale":
        cmd_scale()
    elif a.cmd == "warning":
        cmd_warning()
    elif a.cmd == "transfer":
        cmd_transfer(a.family, a.n)
    elif a.cmd == "arch_search":
        cmd_arch_search()
    elif a.cmd == "arch_screen":
        cmd_arch_screen()
    elif a.cmd == "quality":
        cmd_quality()
    elif a.cmd == "arch_static":
        cmd_arch_static()
    elif a.cmd == "transfer_kall":
        cmd_transfer_kall(a.family, a.n)


if __name__ == "__main__":
    main()
