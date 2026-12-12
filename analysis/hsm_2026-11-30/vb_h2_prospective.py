"""Van Beers H2, prospective revision (audit LXIV-05): every predictor comes from an EARLIER flight of the same
session; the target is the current flight's track error. No contemporaneous energy.

Also: P_mean and E_per_s are nearly collinear, so only one energy metric enters (E_per_s, per protocol note).
Dose is the damage fraction from FIDINFO, known before the flight, and is used as a design variable.
Original check_h2_baseline.py is kept unchanged.

Usage: python vb_h2_prospective.py <van_beers analysis folder>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

VB = Path(sys.argv[1]) / "out"
OUT = Path(__file__).parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
lines = []


def say(m=""):
    print(m)
    lines.append(str(m))


f = pd.read_csv(VB / "flights_dragonfly.csv")
f = f[f.get("error").isna()] if "error" in f.columns else f
f = (
    f.dropna(subset=["track_rms_m", "P_mean_W", "E_per_s_W"])
    .sort_values(["session", "flight_id"])
    .copy()
)
f["dose"] = f["dmg_frac"] / 10.0
g = f.groupby("session")
f["prev_track"] = g["track_rms_m"].shift(1)
f["prev_E_per_s"] = g["E_per_s_W"].shift(1)
f["prev_P_mean"] = g["P_mean_W"].shift(1)
d = f.dropna(subset=["prev_track", "prev_E_per_s"]).copy()
say(
    f"prospective rows: {len(d)} (first flight of each session dropped), sessions {d['session'].nunique()}"
)

y = d["track_rms_m"].to_numpy()
groups = d["session"].to_numpy()


def loso(cols):
    pred = np.full(len(d), np.nan)
    for s in np.unique(groups):
        tr, te = groups != s, groups == s
        if not cols:
            pred[te] = y[tr].mean()
            continue
        X = sm.add_constant(d[cols].astype(float).to_numpy(), has_constant="add")
        m = sm.OLS(y[tr], X[tr]).fit()
        pred[te] = m.predict(X[te])
    return float(np.sqrt(np.mean((y - pred) ** 2))), pred


rmse = {}
rmse["mean"], _ = loso([])
rmse["persistence (prev_track)"] = float(np.sqrt(np.mean((y - d["prev_track"].to_numpy()) ** 2)))
rmse["prev_track OLS"], _ = loso(["prev_track"])
rmse["prev_track + dose"], _ = loso(["prev_track", "dose"])
rmse["prev_track + dose + prev_E_per_s"], _ = loso(["prev_track", "dose", "prev_E_per_s"])
rmse["prev_track + prev_E_per_s (no dose)"], _ = loso(["prev_track", "prev_E_per_s"])
for k, v in rmse.items():
    say(f"  {k:38s} LOSO RMSE = {v:.5f} m")
gain = 100 * (rmse["prev_track + dose + prev_E_per_s"] / rmse["prev_track + dose"] - 1)
say(f"energy increment over prev_track + dose: {gain:+.2f} % RMSE (rule: <= -5 % to count)")
say(
    f"collinearity check corr(P_mean, E_per_s) = {np.corrcoef(d['P_mean_W'], d['E_per_s_W'])[0, 1]:.4f}"
)
say("")
say("Note: DragonFly only (track error available). HoverFly has no position data, so no H2 there.")
d.to_csv(OUT / "vb_h2_prospective_rows.csv", index=False)
(OUT / "vb_h2_prospective_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
