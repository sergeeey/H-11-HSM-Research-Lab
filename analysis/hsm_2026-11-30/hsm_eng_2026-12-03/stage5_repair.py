"""Stage 5, exploratory: repair dynamics for equal-arc designs (protocol A3, section 7b).

Designs (E = 2Km arcs each):
  dedicated    Km service units {k} + Km repairers {K}      N = 2Km
  self_repair  Km units {k, K}                              N = Km
Requirement r0 = (m-1,...). Exact BFS metrics per damage set: t_svc, t_full.

Run: python stage5_repair.py -> results_stage5/repair_profile.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from hsm_eng.repair import repair_times

OUT = Path("results_stage5")
OUT.mkdir(exist_ok=True)


def dedicated(K: int, m: int) -> tuple[list[frozenset[int]], list[int]]:
    caps = [frozenset({k}) for k in range(K) for _ in range(m)]
    caps += [frozenset({K}) for _ in range(K * m)]
    return caps, [m - 1] * K


def self_repair(K: int, m: int) -> tuple[list[frozenset[int]], list[int]]:
    caps = [frozenset({k, K}) for k in range(K) for _ in range(m)]
    return caps, [m - 1] * K


def self_repair_n2(K: int, m: int) -> tuple[list[frozenset[int]], list[int]]:
    """Protocol A3b: equal N with dedicated (2Km units), each unit {k, R}, 2m per kind."""
    caps = [frozenset({k, K}) for k in range(K) for _ in range(2 * m)]
    return caps, [m - 1] * K


def profile(caps: list[frozenset[int]], r: list[int]) -> dict[str, dict]:
    from itertools import combinations

    N = len(caps)
    out: dict[str, dict] = {}
    for f in range(0, N + 1):
        n = 0
        rec = 0
        tf_sum = 0
        svc_ok = 0
        for X in combinations(range(N), f):
            n += 1
            t_svc, t_full = repair_times(caps, r, X)
            if t_full is not None:
                rec += 1
                tf_sum += t_full
            if t_svc is not None:
                svc_ok += 1
        out[f"f{f}"] = {
            "subsets": n,
            "full_recovery_frac": round(rec / n, 4),
            "mean_t_full_recovered": round(tf_sum / rec, 3) if rec else None,
            "service_restored_frac": round(svc_ok / n, 4),
        }
    return out


def main() -> None:
    res: dict[str, dict] = {}
    for K, m in [(2, 2), (3, 2)]:
        t0 = time.perf_counter()
        block: dict[str, object] = {}
        variants = [
            ("dedicated", dedicated),
            ("self_repair", self_repair),
            ("self_repair_N2", self_repair_n2),
        ]
        for name, fac in variants:
            caps, r = fac(K, m)
            block[name] = {
                "N": len(caps),
                "arcs": sum(len(c) for c in caps),
                "profile": profile(caps, r),
            }
        block["seconds"] = round(time.perf_counter() - t0, 2)
        res[f"K{K}_m{m}"] = block
    (OUT / "repair_profile.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
