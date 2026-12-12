"""Post-hoc robustness and exploratory analyses (NOT pre-registered; labelled as such in RESULTS.md).

1. H1 with two extra covariates: flight order within session (repeated-flight drift) and mean
   battery voltage (sag proxy). Clusters = session.
2. H3 exploratory: per family and damage level, median power ratio vs median track_rms ratio
   against the undamaged reference of the same session and family (DragonFly).

Usage: python robustness_and_exploratory.py   (reads out/*.csv written by analyze_flights.py)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

OUT = Path(__file__).parent / "out"
lines = []


def say(msg=""):
    print(msg)
    lines.append(str(msg))


def h1_covariates(path: Path, label: str):
    d = pd.read_csv(path)
    d = d.dropna(subset=["log_ratio", "dose", "V_mean_V"]).copy()
    d["order"] = d.groupby("session")["flight_id"].rank(method="first")
    d["order_c"] = d["order"] - d["order"].mean()
    d["V_c"] = d["V_mean_V"] - d["V_mean_V"].mean()
    groups = d["session"].astype("category").cat.codes
    for name, cols in [
        ("dose only", ["dose"]),
        ("dose + order", ["dose", "order_c"]),
        ("dose + order + battery V", ["dose", "order_c", "V_c"]),
    ]:
        X = sm.add_constant(d[cols].astype(float))
        m = sm.OLS(d["log_ratio"], X).fit(cov_type="cluster", cov_kwds={"groups": groups})
        ci = m.conf_int().loc["dose"]
        say(
            f"{label} | {name}: dose {m.params['dose']:+.4f} "
            f"(95% CI {ci[0]:+.4f}..{ci[1]:+.4f}), n={len(d)}, sessions={groups.nunique()}"
        )


say("== Post-hoc H1 covariates (not pre-registered)")
h1_covariates(OUT / "h1_dragonfly_rows.csv", "DragonFly all families (family-normalised)")
h1_covariates(OUT / "h1_hoverfly_rows.csv", "HoverFly hover")

say("\n== Exploratory H3 (DragonFly): median ratio to same-session undamaged reference")
say("Columns: family, damage %, n, median power ratio, median track_rms ratio")
h2 = pd.read_csv(OUT / "h1_dragonfly_rows.csv")
tr = pd.read_csv(OUT / "h2_dragonfly_rows.csv")[["flight_id", "track_rms_m"]]
h2 = h2.drop(columns=[c for c in ["track_rms_m"] if c in h2.columns]).merge(tr, on="flight_id", how="left")
ref_track = (
    h2[h2["dmg_frac"] == 0].groupby(["session", "family"])["track_rms_m"].median().rename("tref")
)
h2 = h2.join(ref_track, on=["session", "family"])
h2["track_ratio"] = h2["track_rms_m"] / h2["tref"]
rows = []
for (fam, lvl), g in h2.groupby(["family", "dmg_frac"]):
    if fam == "other":
        continue
    rows.append(
        {
            "family": fam,
            "dmg_pct": lvl,
            "n": int(g["track_ratio"].notna().sum()),
            "power_ratio_med": round(float(np.exp(g["log_ratio"].median())), 3),
            "track_ratio_med": round(float(g["track_ratio"].median()), 3)
            if g["track_ratio"].notna().any()
            else np.nan,
        }
    )
tbl = pd.DataFrame(rows)
say(tbl.to_string(index=False))
tbl.to_csv(OUT / "h3_exploratory_table.csv", index=False)
say(
    "\nReading: H3 needs power to rise (>=5 %) before track error rises (>=20 %). "
    "Compare the rows above by damage level; this is descriptive only."
)
(OUT / "robustness_and_exploratory.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
