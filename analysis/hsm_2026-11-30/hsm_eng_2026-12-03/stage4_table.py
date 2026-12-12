"""Print the structural service-recovery profile as a table (reads results_stage4/structure_profile.json)."""

from __future__ import annotations

import json
from pathlib import Path

DATA = json.loads(Path("results_stage4/structure_profile.json").read_text(encoding="utf-8"))
KEYS = ["reference_n17", "candidate_B_n17", "G2_n50_base", "G2_n50_climb_best"]
FS = range(1, 13)

print("config".ljust(20) + " ".join(f"S{f:<5}" for f in FS) + "  tol")
for key in KEYS:
    vals = [DATA[key][f"S{f}"]["S"] for f in FS]
    tol = sum(vals) / len(vals)
    print(key.ljust(20) + " ".join(f"{v:<6.4f}" for v in vals) + f" {tol:.4f}")
