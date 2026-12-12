"""Stage 5, exploratory: price sweep over the designs recorded in results_stage5/flex_profile.json.

Protocol: PROTOCOL_stage5_flex.md section 7a (amendment A2, fixed before this run).
Cost C = rho * N + E (unit price rho, arc price 1). Value V = tau / C.
For each (K, m) block, the design with max V is reported for each rho; the sign change is rho*.

Run: python stage5_cost.py -> results_stage5/cost_sweep.json
"""

from __future__ import annotations

import json
from pathlib import Path

RHOS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0]
SRC = Path("results_stage5/flex_profile.json")
OUT = Path("results_stage5/cost_sweep.json")


def designs_by_block(data: dict) -> dict[tuple[int, int], list[dict]]:
    blocks: dict[tuple[int, int], list[dict]] = {}
    for e in data["grid"]:
        blocks.setdefault((e["K"], e["m"]), []).extend(e["rows"])
    for e in data["equal_arcs"]:
        blocks.setdefault((e["K"], e["m"]), []).extend(e["rows"])
    return blocks


def main() -> None:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    blocks = designs_by_block(data)
    res: dict[str, list[dict]] = {}
    for (K, m), rows in sorted(blocks.items()):
        out_rows = []
        for rho in RHOS:
            best = None
            for r in rows:
                C = rho * r["N"] + r["arcs"]
                V = r["tau"] / C
                if best is None or V > best[1]:
                    best = (r["design"], V, C)
            out_rows.append(
                {"rho": rho, "best": best[0], "V": round(best[1], 5), "C": round(best[2], 3)}
            )
        res[f"K{K}_m{m}"] = out_rows
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
