"""Renes HRR-E01 analysis, following PROTOCOL_renes.md (written before this run).

Usage: python renes_analysis.py <functional_dataset.xlsx>
Writes out/renes_*.csv and out/renes_results.txt
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

path = sys.argv[1]
OUT = Path(__file__).parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
lines = []


def say(msg=""):
    print(msg)
    lines.append(str(msg))


BCP = "Bacterial carbon production (ng C/L/hour)"
ABU = "Bacterial abundance (Cells/mL)"
TEMP = "Temperature treatment"
REP = "replicate within treatment"
PH = "pH treatment"
# WHY: the sheets hold some non-numeric cells (text placeholders); coerce so NaN stays NaN and is counted.
NUM_COLS = [
    BCP,
    ABU,
    "B-glucosidase activity (nmol/L/h)",
    "Cellobiohydrolase activity (nmol/L/h)",
    "B-gluc activity (nmol/L/h)",
    "cbh activity (nmol/L/h)",
]

e1 = pd.read_excel(path, sheet_name="Experiment_1")
e2 = pd.read_excel(path, sheet_name="Experiment_2")
for d in (e1, e2):
    d.columns = [str(c).strip() for c in d.columns]
    for c in [x for x in NUM_COLS if x in d.columns]:
        d[c] = pd.to_numeric(d[c], errors="coerce")

# Parent state before split: Exp1 day 28 (BCP, abundance)
p28 = e1[e1["day"] == 28][[TEMP, REP, BCP, ABU]].rename(
    columns={BCP: "parent_bcp28", ABU: "parent_abu28"}
)

# Log ratio shock vs sibling control, per parent and day
sh = e2[e2[PH] == "Shock"].set_index([TEMP, REP, "day"])
co = e2[e2[PH] == "Control"].set_index([TEMP, REP, "day"])
common = sh.index.intersection(co.index)
lr_bcp = np.log(sh.loc[common, BCP] / co.loc[common, BCP]).rename("lr_bcp").reset_index()
lr_abu = np.log(sh.loc[common, ABU] / co.loc[common, ABU]).rename("lr_abu").reset_index()
lr = lr_bcp.merge(lr_abu, on=[TEMP, REP, "day"]).sort_values([TEMP, REP, "day"])
lr.to_csv(OUT / "renes_logratios.csv", index=False)

say("== Observed shock/control log ratios (BCP) at each day, mean over parents by history")
say(lr.groupby([TEMP, "day"])["lr_bcp"].mean().unstack().round(3).to_string())
say("")

# Metrics (protocol): resistance at first observed post-pulse day 29; recovery = AUC of |lr| over
# observed days 28..34 (trapezoid, real day spacing) + endpoint |lr| at day 34.
rows = []
for (t, r), g in lr.groupby([TEMP, REP]):
    g = g.sort_values("day")
    # WHY: 'ND' (not determined) cells are missing, not zero; the AUC uses only observed days
    # (no interpolation) and the parent is flagged through NaN in the affected metric.
    g = g.dropna(subset=["lr_bcp"])
    a = np.abs(g["lr_bcp"].values)
    days = g["day"].values.astype(float)
    res = (
        float(np.abs(g.loc[g["day"] == 29, "lr_bcp"]).iloc[0]) if (g["day"] == 29).any() else np.nan
    )
    # WHY: a recovery AUC needs the post-shock point (day 29) and the endpoint (day 34); with one
    # point the trapezoid is 0 by construction, which would be a false "perfect recovery".
    have_end = (g["day"] == 34).any() and (g["day"] == 29).any()
    auc = float(np.trapezoid(a, days)) if (have_end and len(a) >= 2) else np.nan
    end = (
        float(np.abs(g.loc[g["day"] == 34, "lr_bcp"]).iloc[0]) if (g["day"] == 34).any() else np.nan
    )
    rows.append(
        {"history": t, "replicate": r, "R_res_d29": res, "R_rec_auc": auc, "R_end_d34": end}
    )
met = pd.DataFrame(rows)
p28_b = p28.copy()
met = met.merge(p28_b, left_on=["history", "replicate"], right_on=[TEMP, REP], how="left").drop(
    columns=[TEMP, REP]
)
met.to_csv(OUT / "renes_metrics.csv", index=False)
say("== Per-parent metrics")
say(met.round(4).to_string(index=False))
say("")


# H-R1: history effect on R_res and R_rec; exact permutation over all splits of 8 parents (35 vs control)
def perm_test(a, b):
    obs = np.mean(a) - np.mean(b)
    pool = np.concatenate([a, b])
    n = len(a)
    cnt = total = 0
    for idx in itertools.combinations(range(len(pool)), n):
        mask = np.zeros(len(pool), bool)
        mask[list(idx)] = True
        d = pool[mask].mean() - pool[~mask].mean()
        total += 1
        if abs(d) >= abs(obs) - 1e-12:
            cnt += 1
    return obs, cnt / total


for metric in ["R_res_d29", "R_rec_auc", "R_end_d34"]:
    ctrl = met.loc[met["history"] == "Control", metric].dropna().values
    h35 = met.loc[met["history"] == "35°C Pulses", metric].dropna().values
    h25 = met.loc[met["history"] == "25°C pulses", metric].dropna().values
    if len(ctrl) and len(h35):
        obs, p = perm_test(h35, ctrl)
        say(
            f"H-R1 {metric}: 35°C - control = {obs:+.4f} (n={len(h35)} vs {len(ctrl)}), exact two-sided-equivalent p = {p:.3f}"
        )
    if len(ctrl) and len(h25):
        obs2, p2 = perm_test(h25, ctrl)
        say(f"    {metric}: 25°C - control = {obs2:+.4f}, p = {p2:.3f}")
say("Decision rule (PROTOCOL): H-R1 supported only if R_res difference >= 0.2 AND p <= 0.05.")
say("")

# H-R2: LOPO prediction of R_rec. Baselines: persistence (R_res), mean. Model: ridge on day-28 parent state.
met = met.reset_index(drop=True)
# Complete cases only (parents with ND-driven missing metrics are dropped from H-R2, count reported).
cc = met[["R_rec_auc", "R_res_d29", "parent_bcp28", "parent_abu28"]].notna().all(axis=1)
say(f"H-R2 complete parents: {int(cc.sum())} of {len(met)}")
met = met[cc].reset_index(drop=True)
y = met["R_rec_auc"].values
persist = met["R_res_d29"].values
mean_pred = np.array([met.loc[met.index != i, "R_rec_auc"].mean() for i in met.index])
X = met[["parent_bcp28", "parent_abu28"]].values
X = np.log(X)
pred_ridge = np.zeros(len(met))
for i in range(len(met)):
    tr = np.arange(len(met)) != i
    mu, sd = X[tr].mean(0), X[tr].std(0)
    m = Ridge(alpha=1.0).fit((X[tr] - mu) / sd, y[tr])
    pred_ridge[i] = m.predict(((X[i] - mu) / sd).reshape(1, -1))[0]


def rmse(p):
    return float(np.sqrt(np.nanmean((y - p) ** 2)))


say(
    f"H-R2 LOPO RMSE: persistence(R_res, unscaled)={rmse(persist):.4f}, mean={rmse(mean_pred):.4f}, ridge(day28 state)={rmse(pred_ridge):.4f}"
)
say(
    f"Decision rule as written (unscaled persistence): ridge <= 0.9 * persistence? {rmse(pred_ridge) <= 0.9 * rmse(persist)}"
)
# POST-PROTOCOL AMENDMENT (recorded in RESULTS): unscaled persistence mixes units (R_res is one log
# ratio, R_rec an AUC over days). The stronger baseline is LOPO linear persistence fitted on training parents.
pred_lin = np.zeros(len(met))
for i in range(len(met)):
    tr = np.arange(len(met)) != i
    b1, b0 = np.polyfit(persist[tr], y[tr], 1)
    pred_lin[i] = b0 + b1 * persist[i]
say(f"Amended strong persistence (LOPO linear on R_res): RMSE={rmse(pred_lin):.4f}")
say(
    f"Amended decision: ridge <= 0.9 * best simple baseline? {rmse(pred_ridge) <= 0.9 * min(rmse(pred_lin), rmse(mean_pred))}"
)
say(
)
say(
    "Note: one-parent-out here removes one parent (its two daughters are in the same parent row in this metric table)."
)
say("")

# Descriptive enzyme check (not used for recovery rate)
enz = e2[e2[PH] == "Shock"].dropna(subset=["B-glucosidase activity (nmol/L/h)"])
say(f"Enzyme rows (Shock, non-missing, descriptive only): {len(enz)}")
(OUT / "renes_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
