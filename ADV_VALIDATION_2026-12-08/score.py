"""Скоринг ADV_VALIDATION_2026-12-08 по PROTOCOL.md.

Истинные семейства и параметры восстанавливаются из seed через make_instances
только в памяти. Скрипт печатает агрегаты и исходы по экземплярам, параметры не выводит.
Запуск: python score.py
"""

import json
import math
import os
import statistics
from collections import Counter
from typing import Any, Optional

from make_instances import FAMILIES, family, f, params

HERE: str = os.path.dirname(os.path.abspath(__file__))
RES: str = os.path.join(HERE, "results")
SEEDS: list[int] = list(range(1, 9))
ARMS: list[str] = ["N", "F", "GF", "N3"]
TEST_X: list[float] = [0.1, 0.5, 0.9]
REPS_N3: int = 3
ALPHA: float = 0.05


def load_run(seed: int, arm: str, rep: int) -> Optional[dict[str, Any]]:
    # WHY: agents may wrap JSON in text; take the outermost braces and treat parse failures as missing.
    path = os.path.join(RES, f"I{seed}_{arm}_{rep}.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def read_label(obj: dict[str, Any]) -> str:
    raw = str(obj.get("label", "")).strip().lower()
    return raw if raw in FAMILIES else "other"


def read_pred(obj: dict[str, Any]) -> Optional[list[float]]:
    pred = obj.get("pred")
    if not isinstance(pred, dict):
        return None
    out: list[float] = []
    for x in TEST_X:
        try:
            val = float(pred.get(str(x)))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(val):
            return None
        out.append(val)
    return out


def rmse(pred: list[float], truth: list[float]) -> float:
    return math.sqrt(sum((p - t) ** 2 for p, t in zip(pred, truth)) / len(truth))


def score_single(
    obj: Optional[dict[str, Any]], fam: str, truth: list[float]
) -> Optional[dict[str, Any]]:
    if obj is None:
        return None
    label = read_label(obj)
    pred = read_pred(obj)
    return {
        "label": label,
        "correct": label == fam,
        "rmse": rmse(pred, truth) if pred is not None else None,
    }


def score_n3(
    objs: list[Optional[dict[str, Any]]], fam: str, truth: list[float]
) -> Optional[dict[str, Any]]:
    runs = [o for o in objs if o is not None]
    if len(runs) < REPS_N3:
        return None
    labels = [read_label(o) for o in runs]
    preds = [read_pred(o) for o in runs]
    if any(p is None for p in preds):
        return None
    top, count = Counter(labels).most_common(1)[0]
    majority = top if count >= 2 else "no_majority"
    median_pred = [
        statistics.median(p[i] for p in preds if p is not None) for i in range(len(TEST_X))
    ]
    return {
        "label": majority,
        "correct": majority == fam,
        "rmse": rmse(median_pred, truth),
        "labels": labels,
    }


def sign_test(wins_a: int, wins_b: int) -> float:
    # Exact two-sided sign test on discordant pairs; ties are dropped.
    n = wins_a + wins_b
    if n == 0:
        return 1.0
    k = min(wins_a, wins_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def mark(item: Optional[dict[str, Any]]) -> str:
    if item is None:
        return "--"
    return "ok" if item["correct"] else "x"


def main() -> None:
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        fam = family(seed)
        p = params(seed)
        truth = [f(p, x) for x in TEST_X]
        row: dict[str, Any] = {"seed": seed, "family": fam}
        row["N"] = score_single(load_run(seed, "N", 1), fam, truth)
        row["F"] = score_single(load_run(seed, "F", 1), fam, truth)
        row["GF"] = score_single(load_run(seed, "GF", 1), fam, truth)
        row["N3"] = score_n3([load_run(seed, "N3", k) for k in range(1, REPS_N3 + 1)], fam, truth)
        rows.append(row)

    print("seed  family      N    F    GF   N3   | rmse N      F       GF      N3")
    for r in rows:
        rm = []
        for a in ARMS:
            item = r[a]
            rm.append("  --   " if item is None or item["rmse"] is None else f"{item['rmse']:.4f}")
        print(
            f"I{r['seed']:<4} {r['family']:<11} "
            f"{mark(r['N']):<4} {mark(r['F']):<4} {mark(r['GF']):<4} {mark(r['N3']):<4} | "
            + "  ".join(rm)
        )

    complete = [r for r in rows if all(r[a] is not None and r[a]["rmse"] is not None for a in ARMS)]
    print(f"\ncomplete instances (all arms valid): {len(complete)} of {len(rows)}")
    if len(complete) == 0:
        print("no complete instances: nothing to test")
        return

    comparisons = [("F", "N"), ("GF", "N"), ("N3", "N"), ("GF", "N3")]
    adv: dict[tuple[str, str], bool] = {}
    for x, y in comparisons:
        wins_x = sum(1 for r in complete if r[x]["correct"] and not r[y]["correct"])
        wins_y = sum(1 for r in complete if r[y]["correct"] and not r[x]["correct"])
        ties = len(complete) - wins_x - wins_y
        p_val = sign_test(wins_x, wins_y)
        diffs = [r[y]["rmse"] - r[x]["rmse"] for r in complete]  # positive favours x
        mean_d = statistics.mean(diffs)
        med_d = statistics.median(diffs)
        advantage = p_val < ALPHA and wins_x > wins_y and mean_d >= 0
        adv[(x, y)] = advantage
        print(
            f"{x} vs {y}: wins_{x}={wins_x} wins_{y}={wins_y} ties={ties} "
            f"p={p_val:.4f} mean_rmse_gain={mean_d:+.4f} median_rmse_gain={med_d:+.4f} "
            f"-> {'ADVANTAGE' if advantage else 'not declared'}"
        )

    cost_attributed = adv[("N3", "N")] and not adv[("F", "N3")] and not adv[("GF", "N3")]
    print(f"\ncompute-attributed (N3 > N, neither F nor GF > N3): {cost_attributed}")
    print(f"NOT DETERMINED for every comparison above: {not any(adv.values())}")


if __name__ == "__main__":
    main()
