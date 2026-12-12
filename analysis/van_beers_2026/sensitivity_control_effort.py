"""Post-hoc sensitivity (NOT pre-registered): does the HoverFly damage-power association survive
adjustment for control effort (mean RC throttle during the active window)?

Usage: python sensitivity_control_effort.py <extracted_root>
Reads the per-flight tables written by analyze_flights.py; recomputes throttle from raw logs.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(sys.argv[1])
HERE = Path(__file__).parent
OUT = HERE / "out"
lines = []


def say(msg=""):
    print(msg)
    lines.append(str(msg))


def throttle_for(
    drone_folder: str, fl_name: str, onboard_col: str, thr_mean_col: str, mcols, active_thr
):
    fl = pd.read_csv(ROOT / drone_folder / fl_name)
    fl.columns = [c.strip() for c in fl.columns]
    rows = {}
    for _, r in fl.iterrows():
        name = str(r[onboard_col]).strip() + ".csv"
        hits = list((ROOT / drone_folder).rglob(name))
        if len(hits) != 1:
            continue
        df = pd.read_csv(hits[0], low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        m = df[mcols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
        act = np.where((m > active_thr).values)[0]
        if len(act) < 10:
            continue
        win = slice(act[0], act[-1] + 1)
        thr = pd.to_numeric(df[thr_mean_col], errors="coerce").values[win]
        rows[(name)] = float(np.nanmean(thr))
    return rows


hv_rows = pd.read_csv(OUT / "h1_hoverfly_rows.csv")
dy_rows = pd.read_csv(OUT / "h1_dragonfly_rows.csv")

th_hv = throttle_for(
    "flight_hoverfly_exp",
    "HoverFly_file_log.csv",
    "Onboard Name",
    "rcCommand[0]",
    ["motor[0]", "motor[1]", "motor[2]", "motor[3]"],
    300,
)
th_dy = throttle_for(
    "flight_dragonfly_exp",
    "DragonFly_file_log.csv",
    "Onboard Name",
    "rcCommand[0]",
    ["motor[0]", "motor[1]", "motor[2]", "motor[3]"],
    0.15,
)
hv_rows["throttle_mean"] = (hv_rows["log"].astype(str) + ".csv").map(th_hv)
dy_rows["throttle_mean"] = (dy_rows["log"].astype(str) + ".csv").map(th_dy)


def fit(df: pd.DataFrame, label: str):
    d = df.dropna(subset=["throttle_mean", "log_ratio", "dose"]).copy()
    d["throttle_c"] = d["throttle_mean"] - d["throttle_mean"].mean()
    groups = d["session"].astype("category").cat.codes
    for name, cols in [("dose only", ["dose"]), ("dose + throttle", ["dose", "throttle_c"])]:
        X = sm.add_constant(d[cols].astype(float))
        m = sm.OLS(d["log_ratio"], X).fit(cov_type="cluster", cov_kwds={"groups": groups})
        ci = m.conf_int().loc["dose"]
        say(
            f"{label} | {name}: dose coef={m.params['dose']:+.4f} "
            f"(95% CI {ci[0]:+.4f}..{ci[1]:+.4f}), n={len(d)}, clusters={groups.nunique()}"
        )
    r = np.corrcoef(d["dose"], d["throttle_c"])[0, 1]
    say(f"{label} | corr(dose, throttle) = {r:+.3f}")


say("POST-HOC sensitivity (not pre-registered): control-effort adjustment")
fit(hv_rows, "HoverFly")
fit(dy_rows[dy_rows["family"] == "circle"], "DragonFly circle")
fit(dy_rows[dy_rows["family"] == "SP"], "DragonFly SP")
fit(dy_rows[dy_rows["family"] == "hover"], "DragonFly hover")
(OUT / "sensitivity_control_effort.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
