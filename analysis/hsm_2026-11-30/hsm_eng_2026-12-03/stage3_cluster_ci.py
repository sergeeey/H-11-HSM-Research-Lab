"""Cluster-aware confidence intervals for paired differences (stage 3 follow-up, no new simulation).

Episodes share topologies: confirmatory episodes 6001..6200 use topology seeds 5001..5050,
four episodes each (see stage3_sim.py, CONF_SEEDS). Naive 1.96*SD/sqrt(n) treats the 200
episodes as independent; here each topology is one cluster, and the CI uses the spread of
the 50 cluster means with a t quantile (df = 49).

Run: python stage3_cluster_ci.py  -> results_stage3/q6_clustered_ci.json
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

OUT = Path("results_stage3")
T975_DF49 = 2.0096  # two-sided 95% t quantile, df = 49 (50 clusters)


def _cluster_ci(values_by_topo: dict[int, list[float]]) -> dict:
    """Mean over clusters of cluster means; CI from the between-cluster SD."""
    means = [statistics.fmean(v) for v in values_by_topo.values()]
    k = len(means)
    mu = statistics.fmean(means)
    se = statistics.stdev(means) / k**0.5
    return {
        "mean": round(mu, 3),
        "ci95_cluster": round(T975_DF49 * se, 3),
        "clusters": k,
        "episodes": sum(len(v) for v in values_by_topo.values()),
    }


def _naive_ci(values: list[float]) -> dict:
    mu = statistics.fmean(values)
    return {
        "mean": round(mu, 3),
        "ci95_naive": round(1.96 * statistics.stdev(values) / len(values) ** 0.5, 3),
    }


def _group(rows: list[dict], key_topo, diff) -> dict[int, list[float]]:
    g: dict[int, list[float]] = {}
    for idx, r in enumerate(rows):
        g.setdefault(key_topo(idx, r), []).append(diff(r))
    return g


def kall_block(family: str, n: int) -> dict:
    """E82 control file: topology of episode index idx is 5001 + idx % 50 (stage3_sim.py)."""
    data = json.loads((OUT / f"q4_kall_control_{family}_n{n}.json").read_text(encoding="utf-8"))
    rows = data["rows"]
    diff = lambda r: r["hsm"]["downtime"] - r["optimizer_all"]["downtime"]  # noqa: E731
    d_all = [diff(r) for r in rows]
    by_topo = _group(rows, lambda idx, r: 5001 + idx % 50, diff)
    return {
        "contrast": "hsm - optimizer_all (k = all eligible), downtime",
        "clustered": _cluster_ci(by_topo),
        "naive": _naive_ci(d_all),
    }


def transfer_block(family: str, n: int) -> dict:
    """Q4 file (k = 4 candidates): contrasts against optimizer_reorg, grouped by topo_seed."""
    data = json.loads((OUT / f"q4_transfer_{family}_n{n}.json").read_text(encoding="utf-8"))
    rows = data["rows"]
    out = {}
    for name in ("runbook_reorg", "hsm"):
        diff = lambda r, nm=name: r[nm]["downtime"] - r["optimizer_reorg"]["downtime"]  # noqa: E731
        by_topo = _group(rows, lambda idx, r: r["topo_seed"], diff)
        out[f"{name}-optimizer_reorg:downtime"] = {
            "clustered": _cluster_ci(by_topo),
            "naive": _naive_ci([diff(r) for r in rows]),
        }
    return out


def main() -> None:
    res = {
        "method": "paired differences; episodes clustered by topology (50 clusters x 4 episodes); "
        "t(0.975, df=49) = 2.0096; naive CI kept for comparison only",
        "kall_k_all": {f"{f}_n50": kall_block(f, 50) for f in ("G1", "G2")},
        "k4_transfer": {f"{f}_n{n}": transfer_block(f, n) for f in ("G1", "G2") for n in (17, 50)},
    }
    (OUT / "q6_clustered_ci.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
