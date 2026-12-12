"""Stage 1: structural audit of Van Beers et al. raw flight logs (no outcome analysis).

Reads only; writes audit tables to analysis/van_beers_2026/out/.
Usage: python audit_raw.py <extracted_root>
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
OUT = Path(__file__).parent / "out"
OUT.mkdir(parents=True, exist_ok=True)

KEY_TIME = {"dragonfly": "timeUs", "hoverfly": "time (s)"}
KEY_V = {"dragonfly": "vbatLatest", "hoverfly": "vbatLatest (V)"}
KEY_I = {"dragonfly": "amperageLatest", "hoverfly": "amperageLatest (A)"}
KEY_MOT = {
    "dragonfly": ["motor[0]", "motor[1]", "motor[2]", "motor[3]"],
    "hoverfly": ["motor[0]", "motor[1]", "motor[2]", "motor[3]"],
}

rows = []
logs_seen = {}

for drone, folder in [("dragonfly", "flight_dragonfly_exp"), ("hoverfly", "flight_hoverfly_exp")]:
    base = ROOT / folder
    fl = pd.read_csv(base / f"{'DragonFly' if drone == 'dragonfly' else 'HoverFly'}_file_log.csv")
    fidinfo = json.loads((base / "FIDINFO.json").read_text(encoding="utf-8"))
    for p in sorted((base / "Onboard").rglob("LOG*.csv")):
        logs_seen.setdefault(drone, []).append(p.name)
        try:
            # WHY: HoverFly headers are ", "-separated, so names carry leading spaces.
            df = pd.read_csv(p, low_memory=False)
            df.columns = [c.strip() for c in df.columns]
        except Exception as e:  # record, do not hide
            rows.append(
                {"drone": drone, "file": p.name, "folder": p.parent.name, "read_error": str(e)}
            )
            continue
        t_col = KEY_TIME[drone]
        t = pd.to_numeric(df[t_col], errors="coerce")
        if drone == "dragonfly":
            t_s = t / 1e6
        else:
            t_s = t
        dt = np.diff(t_s.dropna().values)
        v = pd.to_numeric(df[KEY_V[drone]], errors="coerce")
        i_a = pd.to_numeric(df[KEY_I[drone]], errors="coerce")
        mot = [pd.to_numeric(df[c], errors="coerce") for c in KEY_MOT[drone]]
        rows.append(
            {
                "drone": drone,
                "file": p.name,
                "folder": p.parent.name,
                "n_rows": len(df),
                "duration_s": float(t_s.max() - t_s.min()) if len(t_s) else np.nan,
                "t_start_s": float(t_s.min()) if len(t_s) else np.nan,
                "t_monotonic_violations": int((dt <= 0).sum()) if len(dt) else np.nan,
                "dt_median_ms": float(np.median(dt) * 1000) if len(dt) else np.nan,
                "dt_max_gap_s": float(np.max(dt)) if len(dt) else np.nan,
                "nan_time": int(t.isna().sum()),
                "nan_voltage": int(v.isna().sum()),
                "nan_current": int(i_a.isna().sum()),
                "volt_min": float(v.min()),
                "volt_max": float(v.max()),
                "curr_min": float(i_a.min()),
                "curr_max": float(i_a.max()),
                "curr_mean": float(i_a.mean()),
                "motor_nan_frac": float(np.mean([m.isna().mean() for m in mot])),
                "motor_min": float(min(m.min() for m in mot)),
                "motor_max": float(max(m.max() for m in mot)),
                "n_cols": df.shape[1],
            }
        )

audit = pd.DataFrame(rows)
if "read_error" not in audit.columns:  # no read failures: keep the summary schema stable
    audit["read_error"] = np.nan
audit.to_csv(OUT / "audit_files.csv", index=False)

# Coverage: file_log Onboard names vs files on disk
cov = []
for drone, folder in [("dragonfly", "flight_dragonfly_exp"), ("hoverfly", "flight_hoverfly_exp")]:
    base = ROOT / folder
    fl = pd.read_csv(base / f"{'DragonFly' if drone == 'dragonfly' else 'HoverFly'}_file_log.csv")
    on_disk = set(logs_seen.get(drone, []))
    named = fl["Onboard Name"].dropna().astype(str).str.strip()
    cov.append(
        {
            "drone": drone,
            "file_log_rows": len(fl),
            "file_log_with_onboard_name": int(named.shape[0]),
            "onboard_names_unique": int(named.nunique()),
            "onboard_names_missing_on_disk": int(
                len(set(named) - {n.replace(".csv", "") for n in on_disk} - set(on_disk))
            ),
            "files_on_disk": len(on_disk),
            "files_not_in_file_log": int(len(on_disk - set(n + ".csv" for n in named))),
        }
    )
pd.DataFrame(cov).to_csv(OUT / "audit_coverage.csv", index=False)

print(pd.DataFrame(cov).to_string(index=False))
print()
print(
    audit.groupby("drone")
    .agg(
        files=("file", "count"),
        read_errors=("read_error", lambda s: int(s.notna().sum())),
        dur_median_s=("duration_s", "median"),
        dur_min_s=("duration_s", "min"),
        dur_max_s=("duration_s", "max"),
        nonmono=("t_monotonic_violations", "sum"),
        nan_V=("nan_voltage", "sum"),
        nan_I=("nan_current", "sum"),
        volt_min=("volt_min", "min"),
        volt_max=("volt_max", "max"),
        curr_min=("curr_min", "min"),
        curr_max=("curr_max", "max"),
        dt_med_ms=("dt_median_ms", "median"),
    )
    .to_string()
)
