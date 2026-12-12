"""Critical-slowing-down style feature for H2 comparison (DragonFly only).

Per flight: lag-1 autocorrelation and variance of the horizontal position error inside the active
window (the standard early-warning pair). Then LOSO comparison: prev_track + dose vs + CSD features
vs + energy. Usage: python csd_feature.py <extracted_root>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(sys.argv[1])
OUT = Path(__file__).parent / "out"
d = pd.read_csv(OUT / "h2_dragonfly_rows.csv")
fl = pd.read_csv(ROOT / "flight_dragonfly_exp" / "DragonFly_file_log.csv")
fl.columns = [c.strip() for c in fl.columns]
name_by_id = {int(r["Flight ID"]): str(r["Onboard Name"]).strip() for _, r in fl.iterrows()}
files = {p.name: p for p in (ROOT / "flight_dragonfly_exp").rglob("LOG*.csv")}


def csd(row):
    p = files.get(row["log"] + ".csv")
    if p is None:
        return pd.Series({"ac1": np.nan, "var_err": np.nan})
    df = pd.read_csv(p, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    m = (
        df[["motor[0]", "motor[1]", "motor[2]", "motor[3]"]]
        .apply(pd.to_numeric, errors="coerce")
        .mean(axis=1)
    )
    act = np.where((m > 0.15).values)[0]
    if len(act) < 20:
        return pd.Series({"ac1": np.nan, "var_err": np.nan})
    w = slice(act[0], act[-1] + 1)
    ps = (
        df[["pos[0]", "pos[1]", "posSp[0]", "posSp[1]"]]
        .apply(pd.to_numeric, errors="coerce")
        .iloc[w]
    )
    e = np.sqrt(
        (ps["pos[0]"] - ps["posSp[0]"]) ** 2 + (ps["pos[1]"] - ps["posSp[1]"]) ** 2
    ).dropna()
    if len(e) < 20:
        return pd.Series({"ac1": np.nan, "var_err": np.nan})
    x = e.values - e.values.mean()
    ac1 = float(np.sum(x[:-1] * x[1:]) / np.sum(x * x)) if np.sum(x * x) > 0 else np.nan
    return pd.Series({"ac1": ac1, "var_err": float(np.var(e.values))})


feat = d.apply(csd, axis=1)
d = pd.concat([d, feat], axis=1)
d["dose"] = d["dmg_frac"] / 10.0
d = d.dropna(subset=["ac1", "var_err", "prev_track"])
y = d["track_rms_m"]
g = d["session"]


def loso(cols):
    pred = pd.Series(index=y.index, dtype=float)
    for s in g.unique():
        tr, te = g != s, g == s
        X = sm.add_constant(d[cols].astype(float), has_constant="add")
        m = sm.OLS(y[tr], X[tr]).fit()
        pred[te] = m.predict(X[te])
    return float(np.sqrt(np.mean((y - pred) ** 2)))


print(f"n={len(d)}, sessions={g.nunique()}")
print(f"persistence RMSE: {np.sqrt(np.mean((y - d['prev_track']) ** 2)):.5f} m")
print(f"prev_track + dose:                 {loso(['prev_track', 'dose']):.5f} m")
print(f"prev_track + dose + CSD(ac1,var):  {loso(['prev_track', 'dose', 'ac1', 'var_err']):.5f} m")
print(
    f"prev_track + dose + energy:        {loso(['prev_track', 'dose', 'P_mean_W', 'E_per_s_W']):.5f} m"
)
print(
    f"prev_track + dose + CSD + energy:  {loso(['prev_track', 'dose', 'ac1', 'var_err', 'P_mean_W', 'E_per_s_W']):.5f} m"
)
