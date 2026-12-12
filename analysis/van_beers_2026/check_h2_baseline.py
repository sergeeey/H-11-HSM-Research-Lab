"""Diagnostic (post-hoc): why does the H2 base model lose to persistence in leave-one-session-out?

Compares LOSO RMSE of (a) persistence, (b) prev_track-only OLS with intercept, (c) full base.
Usage: python check_h2_baseline.py  (reads out/h2_dragonfly_rows.csv)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

OUT = Path(__file__).parent / "out"
d = pd.read_csv(OUT / "h2_dragonfly_rows.csv")
y = d["track_rms_m"]
g = d["session"]


def loso(cols):
    pred = pd.Series(index=y.index, dtype=float)
    for s in g.unique():
        tr, te = g != s, g == s
        X = (
            sm.add_constant(d[cols].astype(float), has_constant="add")
            if cols
            else pd.DataFrame({"const": np.ones(len(d))}, index=d.index)
        )
        m = sm.OLS(y[tr], X[tr]).fit()
        pred[te] = m.predict(X[te])
    return float(np.sqrt(np.mean((y - pred) ** 2)))


persist = float(np.sqrt(np.mean((y - d["prev_track"]) ** 2)))
print(f"persistence (prev_track as prediction): {persist:.5f} m")
print(f"prev_track OLS with intercept, LOSO:   {loso(['prev_track']):.5f} m")
print(f"mean-only, LOSO:                        {loso([]):.5f} m")
print("session-level track_rms medians:")
print(d.groupby("session")["track_rms_m"].median().round(4).to_string())
print("session-level prev_track medians:")
print(d.groupby("session")["prev_track"].median().round(4).to_string())

# WHY: the pre-registered base carried family/location dummies; a family seen in only one session
# has no training support when that session is held out. Test the energy increment on the simpler base.
d["P_mean_W"] = d["P_mean_W"].astype(float)
print(f"prev_track + energy (P_mean_W, E_per_s_W), LOSO: {loso(['prev_track', 'P_mean_W', 'E_per_s_W']):.5f} m")
print(f"prev_track + dose, LOSO:                          {loso(['prev_track', 'dose']):.5f} m")
d["dose"] = d["dmg_frac"] / 10.0
print(f"prev_track + dose + energy, LOSO:                 {loso(['prev_track', 'dose', 'P_mean_W', 'E_per_s_W']):.5f} m")
