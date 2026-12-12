"""Stage 5, exploratory: functional-role designs at the same current functionality.

Protocol: PROTOCOL_stage5_flex.md (fixed before this run). Designs:
  spec             one kind per unit, m units per kind           N = K*m,   arcs E = N
  chain            cyclic long chain, 2 kinds per unit           N = K*m,   arcs E = 2N
  full             universal, all kinds per unit                 N = K*m,   arcs E = K*N
  spec_redundant   one kind per unit, 2m units per kind          N = 2K*m,  arcs E = 2N  (equal arcs to chain)

Current functionality: r0 = (m, ..., m) for every design (no damage). Metrics: tau (smallest
breaking damage) and S_f (exact enumeration). Equal-arc comparison uses spec_redundant vs chain
and is restricted to total units <= 14 for exact enumeration.

Run: python stage5_flex.py -> results_stage5/flex_profile.json
"""

from __future__ import annotations

import json
from pathlib import Path

from hsm_eng.flex import hall_ok, min_breaking_size, survives_profile

OUT = Path("results_stage5")
OUT.mkdir(exist_ok=True)


def spec(K: int, m: int, per: int | None = None) -> tuple[list[frozenset[int]], list[int]]:
    """One kind per unit. per = units per kind (default m)."""
    per = m if per is None else per
    caps = [frozenset({k}) for k in range(K) for _ in range(per)]
    return caps, [Q(m)] * K


def chain(K: int, m: int) -> tuple[list[frozenset[int]], list[int]]:
    """Cyclic long chain: unit of kind k also covers kind (k+1) mod K."""
    caps = [frozenset({k, (k + 1) % K}) for k in range(K) for _ in range(m)]
    return caps, [Q(m)] * K


def full(K: int, m: int) -> tuple[list[frozenset[int]], list[int]]:
    caps = [frozenset(range(K)) for _ in range(K * m)]
    return caps, [Q(m)] * K


def Q(m: int) -> int:
    """Per-kind requirement r0 = m-1 (amendment A1, see PROTOCOL_stage5_flex.md section 7)."""
    return m - 1


def arcs(caps: list[frozenset[int]]) -> int:
    return sum(len(c) for c in caps)


def row(name: str, caps: list[frozenset[int]], r: list[int]) -> dict:
    assert hall_ok(caps, r), f"{name}: r0 not served at baseline"
    tau = min_breaking_size(caps, r)
    S = survives_profile(caps, r)
    return {
        "design": name,
        "N": len(caps),
        "arcs": arcs(caps),
        "tau": tau,
        "S": {f"S{f}": round(v, 4) for f, v in S.items() if 1 <= f <= len(caps) - 1},
    }


def main() -> None:
    res: dict[str, list[dict]] = {"grid": [], "equal_arcs": []}
    for K in (2, 3, 4):
        for m in (2, 3):
            N = K * m
            if N > 12:
                continue
            entry = {
                "K": K,
                "m": m,
                "rows": [
                    row("spec", *spec(K, m)),
                    row("chain", *chain(K, m)),
                    row("full", *full(K, m)),
                ],
            }
            res["grid"].append(entry)
            if 2 * N <= 14:
                res["equal_arcs"].append(
                    {
                        "K": K,
                        "m": m,
                        "rows": [
                            row("chain", *chain(K, m)),
                            row("spec_redundant", *spec(K, m, per=2 * m)),
                        ],
                    }
                )
    (OUT / "flex_profile.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
