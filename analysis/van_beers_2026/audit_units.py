"""Stage 1c: unit plausibility of telemetry scales (audit only, no damage-outcome comparison).

Quantiles of raw voltage, current and motor commands per drone, on a fixed 1-in-20 row subsample
of each log so the check stays cheap. Usage: python audit_units.py <extracted_root>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
OUT = Path(__file__).parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261129)

cfg = {
    "dragonfly": (
        "flight_dragonfly_exp",
        "vbatLatest",
        "amperageLatest",
        ["motor[0]", "motor[1]", "motor[2]", "motor[3]"],
    ),
    "hoverfly": (
        "flight_hoverfly_exp",
        "vbatLatest (V)",
        "amperageLatest (A)",
        ["motor[0]", "motor[1]", "motor[2]", "motor[3]"],
    ),
}
summary = []
for drone, (folder, vcol, icol, mcols) in cfg.items():
    parts = []
    for p in sorted((ROOT / folder / "Onboard").rglob("LOG*.csv")):
        df = pd.read_csv(p, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        keep = df[[vcol, icol] + mcols].apply(pd.to_numeric, errors="coerce")
        idx = rng.random(len(keep)) < 0.05
        parts.append(keep[idx].assign(file=p.name))
    s = pd.concat(parts, ignore_index=True)
    for col in [vcol, icol] + mcols:
        q = s[col].quantile([0, 0.01, 0.05, 0.5, 0.95, 0.99, 1]).round(3).to_dict()
        summary.append(
            {
                "drone": drone,
                "column": col,
                "n_sampled": int(s[col].notna().sum()),
                **{f"q{k}": v for k, v in q.items()},
            }
        )
    # Telemetry-only sanity: share of rows where any motor is idle-level (<=0).
    summary.append(
        {
            "drone": drone,
            "column": "share_motor_zero",
            "n_sampled": len(s),
            "q0": float((s[mcols] <= 0).any(axis=1).mean()),
        }
    )

out = pd.DataFrame(summary)
out.to_csv(OUT / "audit_units.csv", index=False)
print(out.to_string(index=False))
