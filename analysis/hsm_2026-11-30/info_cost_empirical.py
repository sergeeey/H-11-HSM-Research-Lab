"""Empirical part of PROTOCOL_info_cost_rev1.md (predictive sufficiency P, realised cost descriptive C, no causal claims).

Uses only derived tables from stroebl_rev4 (no new downloads).
Features known at ET: Q22_ET (Ah), HPPC R_ET (median over codes; PRELIMINARY), T, SOC, planned arm (RPT / no RPT).
Realised cost (post-AT, descriptive only): RPT_Ah_dis, RPT_Wh_dis, RPT_hours.
Usage: python info_cost_empirical.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

OUT = Path(__file__).parent / "out"
lines = []


def say(m=""):
    print(m)
    lines.append(str(m))


d = pd.read_csv(OUT / "stroebl_rev4_cells.csv", dtype={"figshare_id": str})
r2 = pd.read_csv(OUT / "stroebl_rev2_cells.csv", dtype={"figshare_id": str})[["figshare_id", "amb_temp_tp", "soc_max_tp"]]
d = d.merge(r2, on="figshare_id", how="left")
pr = pd.read_csv(OUT / "stroebl_rev4_resistance_pairs.csv", dtype={"figshare_id": str})
rr = (
    pr[pr["valid"]]
    .groupby("figshare_id")
    .agg(R_ET=("R_ET_T23", "median"), R_AT=("R_AT_T23", "median"), n_codes=("code", "size"))
    .reset_index()
)
d = d.merge(rr, on="figshare_id", how="left")
m = d[d["mapped"] & d["loss22"].notna()].copy()
m["grp"] = m["tp_meta"].astype(str) + "_s" + m["stage"].astype(str)
m["Q22_ET"] = m["Q22_ET_T23_Ah"]
m["T"] = m["amb_temp_tp"].astype(float)
m["SOC"] = m["soc_max_tp"].astype(float)
m["arm"] = m["rpt_arm"].astype(float)
say(
    f"sample: {len(m)} cells, groups {m['grp'].nunique()}, with R_ET {int(m['R_ET'].notna().sum())}"
)
say(
    "S1 Q2 check: HPPC R_ET is PRELIMINARY (see ERROR_LOG E18); used only as an exploratory feature below."
)


def loso_rmse(cols, data, y="loss22"):
    groups = data["grp"].unique()
    pred = np.full(len(data), np.nan)
    for g in groups:
        tr = (data["grp"] != g).to_numpy()
        te = ~tr
        if not cols:
            pred[te] = data.loc[tr, y].mean()
            continue
        X = sm.add_constant(data[cols].astype(float), has_constant="add")
        f = sm.OLS(data.loc[tr, y], X[tr]).fit()
        pred[te] = f.predict(X[te])
    ok = ~np.isnan(pred)
    return float(np.sqrt(np.mean((data.loc[ok, y] - pred[ok]) ** 2))), pred


def boot_gain(data, cols_base, cols_full, B=1000, seed=3):
    rng = np.random.default_rng(seed)
    g = data["grp"].unique()
    gains = []
    for _ in range(B):
        pick = rng.choice(g, len(g), replace=True)
        bs = pd.concat([data[data["grp"] == p] for p in pick], ignore_index=True)
        r0, _ = loso_rmse(cols_base, bs)
        r1, _ = loso_rmse(cols_full, bs)
        gains.append(1 - r1 / r0)
    gains = np.array(gains)
    return np.percentile(gains, [2.5, 97.5]), float(np.mean(gains > 0))


ok = m.dropna(subset=["Q22_ET", "R_ET"]).copy()
say(f"complete-feature sample for P-tests: {len(ok)}")
r_mean, _ = loso_rmse([], ok)
r_tsoc, _ = loso_rmse(["T", "SOC"], ok)
r_arm, _ = loso_rmse(["T", "SOC", "arm"], ok)
r_q, _ = loso_rmse(["T", "SOC", "Q22_ET"], ok)
r_qr, _ = loso_rmse(["T", "SOC", "Q22_ET", "R_ET"], ok)
say(
    f"LOSO RMSE loss22: mean {r_mean:.5f}; T+SOC {r_tsoc:.5f}; T+SOC+arm {r_arm:.5f}; T+SOC+Q22_ET {r_q:.5f}; T+SOC+Q22_ET+R_ET {r_qr:.5f}"
)
ci, pos = boot_gain(ok, ["T", "SOC"], ["T", "SOC", "Q22_ET", "R_ET"])
say(
    f"H-P1: gain of T+SOC+Q22_ET+R_ET over T+SOC: CI {ci[0] * 100:+.1f}..{ci[1] * 100:+.1f} %; P(gain>0) = {pos:.3f}"
)
ci2, pos2 = boot_gain(ok, ["T", "SOC"], ["T", "SOC", "arm"])
say(
    f"H-P2: gain of planned arm over T+SOC: CI {ci2[0] * 100:+.1f}..{ci2[1] * 100:+.1f} %; P(gain>0) = {pos2:.3f}"
)
say("")
say(
    "H-C1 descriptive: loss22 vs realised RPT Ah discharge within RPT arm (post-AT, NOT a predictor)"
)
r = m[m["rpt_arm"] == 1].dropna(subset=["RPT_Ah_dis"])
X = sm.add_constant(
    pd.get_dummies(r["grp"], drop_first=True)
    .astype(float)
    .assign(RPT_Ah_dis=r["RPT_Ah_dis"].astype(float))
)
f = sm.OLS(r["loss22"].astype(float), X).fit(
    cov_type="cluster", cov_kwds={"groups": r["grp"].astype("category").cat.codes}
)
say(
    f"  coefficient {f.params['RPT_Ah_dis']:+.6f} per Ah (CI {f.conf_int().loc['RPT_Ah_dis'][0]:+.6f}..{f.conf_int().loc['RPT_Ah_dis'][1]:+.6f}), n={int(f.nobs)}"
)
say("")
say(
    "Counterexample scan (listed, not filtered): high realised C with small loss, low C with large loss (RPT arm, top/bottom 5 %)"
)
rr2 = m[m["rpt_arm"] == 1].dropna(subset=["RPT_Ah_dis"]).copy()
hi = rr2.nlargest(5, "RPT_Ah_dis")[["archive", "RPT_Ah_dis", "loss22"]]
lo = rr2.nsmallest(5, "RPT_Ah_dis")[["archive", "RPT_Ah_dis", "loss22"]]
say(hi.to_string(index=False))
say(lo.to_string(index=False))
(OUT / "info_cost_empirical.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
