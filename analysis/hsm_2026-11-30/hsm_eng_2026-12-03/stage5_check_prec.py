"""Stage 5, protocol A4 section 1: check the closed-form recovery probability against BFS output.

P_rec(N, q, f) = 1 - C(N-q, f-q) / C(N, f)  for f >= q,   P_rec = 1 for f < q.
q = number of units that carry the repair kind R (repairers).

Compared with results_stage5/repair_profile.json (exact BFS, rounded to 4 decimals).
Exact rational arithmetic (fractions.Fraction) is used for the formula.

Run: python stage5_check_prec.py
"""

from __future__ import annotations

import json
from fractions import Fraction
from math import comb
from pathlib import Path

PROFILE = Path("results_stage5") / "repair_profile.json"


def p_rec(N: int, q: int, f: int) -> Fraction:
    if f < q:
        return Fraction(1)
    return 1 - Fraction(comb(N - q, f - q), comb(N, f))


def design_params(block: str, variant: str) -> tuple[int, int]:
    """Return (N, q) for a variant, taken from the design definitions (stage5_repair.py)."""
    K = int(block[1])
    m = int(block.split("_m")[1])  # keys look like "K2_m2"
    Km = K * m
    if variant == "dedicated":
        return 2 * Km, Km
    if variant == "self_repair":
        return Km, Km
    if variant == "self_repair_N2":
        return 2 * Km, 2 * Km
    raise ValueError(variant)


def main() -> None:
    data = json.loads(PROFILE.read_text(encoding="utf-8"))
    checked = 0
    mismatches: list[str] = []
    for block, bdata in data.items():
        for variant in ("dedicated", "self_repair", "self_repair_N2"):
            N, q = design_params(block, variant)
            assert bdata[variant]["N"] == N, (block, variant, "N mismatch")
            for key, rec in bdata[variant]["profile"].items():
                f = int(key[1:])
                formula = round(float(p_rec(N, q, f)), 4)
                bfs = rec["full_recovery_frac"]
                checked += 1
                if abs(formula - bfs) > 1e-9:
                    mismatches.append(f"{block} {variant} f={f}: formula {formula} vs BFS {bfs}")
    print(f"checked {checked} rows")
    if mismatches:
        print("MISMATCHES:")
        for line in mismatches:
            print("  ", line)
    else:
        print("all rows match")


if __name__ == "__main__":
    main()
