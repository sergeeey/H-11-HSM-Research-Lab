"""Renes HRR-E01 revision 2 (PROTOCOL_renes_rev2.md): day-28 information horizon, separated targets,
held-history test, explicit ratio checks. Original renes_analysis.py is kept unchanged.

Usage: python renes_analysis_rev2.py <functional_dataset.xlsx>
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


def say(m=""):
    print(m)
    lines.append(str(m))


BCP = "Bacterial carbon production (ng C/L/hour)"
ABU = "Bacterial abundance (Cells/mL)"
TEMP = "Temperature treatment"
REP = "replicate within treatment"
PH = "pH treatment"


def load(sheet):
    d = pd.read_excel(path, sheet_name=sheet, dtype=object)
    d.columns = [str(c).strip() for c in d.columns]
    for c in d.columns[3:]:
        raw = d[c]
        num = pd.to_numeric(raw, errors="coerce")
        bad = raw.notna() & num.isna()
        if bad.any():
            say(
                f"{sheet} | {c}: {int(bad.sum())} non-numeric cells -> treated as missing ({sorted(set(raw[bad].astype(str)))})"
            )
        d[c] = num
    return d


e1, e2 = load("Experiment_1"), load("Experiment_2")
p28 = e1[e1["day"] == 28][[TEMP, REP, BCP, ABU]].rename(columns={BCP: "d28_bcp", ABU: "d28_abu"})

sh = e2[e2[PH] == "Shock"].set_index([TEMP, REP, "day"])
co = e2[e2[PH] == "Control"].set_index([TEMP, REP, "day"])
common = sh.index.intersection(co.index)


def ratio_lr(col):
    s, c = sh.loc[common, col], co.loc[common, col]
    ok = (s > 0) & (c > 0) & np.isfinite(s) & np.isfinite(c)  # explicit checks; no silent coercion
    lr = pd.Series(np.nan, index=common)
    lr[ok] = np.log(s[ok] / c[ok])
    return lr.rename("lr").reset_index()


lr_b = ratio_lr(BCP).rename(columns={"lr": "lr_bcp"})
lr_a = ratio_lr(ABU).rename(columns={"lr": "lr_abu"})
lr = lr_b.merge(lr_a, on=[TEMP, REP, "day"]).sort_values([TEMP, REP, "day"])
lr.to_csv(OUT / "renes_rev2_logratios.csv", index=False)

rows = []
for (t, r), g in lr.groupby([TEMP, REP]):
    g = g.set_index("day")
    b = g["lr_bcp"].dropna()
    a = g["lr_abu"].dropna()
    end = float(abs(b.get(34, np.nan)))
    d29 = float(abs(b.get(29, np.nan)))
    # AUC only with both day 29 and 34 observed; real day spacing; no interpolation
    auc = (
        float(np.trapezoid(np.abs(b.values), b.index.values.astype(float)))
        if (29 in b.index and 34 in b.index)
        else np.nan
    )
    end_a = float(abs(a.get(34, np.nan)))
    rows.append(
        {
            "history": t,
            "replicate": int(r),
            "target_end_bcp": end,
            "target_auc_bcp": auc,
            "resist_d29_bcp": d29,
            "target_end_abu": end_a,
        }
    )
met = (
    pd.DataFrame(rows)
    .merge(p28, left_on=["history", "replicate"], right_on=[TEMP, REP], how="left")
    .drop(columns=[TEMP, REP])
)
met.to_csv(OUT / "renes_rev2_metrics.csv", index=False)
say("== metrics (NaN = not observed, ND excluded)")
say(met.round(4).to_string(index=False))
say()

usable = met.dropna(subset=["target_end_bcp", "target_auc_bcp", "d28_bcp", "d28_abu"]).reset_index(
    drop=True
)
say(f"complete parents for H-R2 (day-28 info, both targets): {len(usable)} of {len(met)}")


def loo_rmse(X, y, model):
    pred = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        if X is None:
            pred[i] = y[tr].mean()
        else:
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd = np.where(sd == 0, 1, sd)
            m = model().fit((X[tr] - mu) / sd, y[tr])
            pred[i] = m.predict(((X[i] - mu) / sd).reshape(1, -1))[0]
    return float(np.sqrt(np.mean((y - pred) ** 2))), pred


def held_history_rmse(X, y, hist):
    res = []
    for h in hist.unique():
        te = (hist == h).to_numpy()
        tr = ~te
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd = np.where(sd == 0, 1, sd)
        m = Ridge(alpha=1.0).fit((X[tr] - mu) / sd, y[tr])
        res.append((y[te] - m.predict((X[te] - mu) / sd)) ** 2)
    return float(np.sqrt(np.mean(np.concatenate(res))))


Xbase = np.log(usable[["d28_bcp", "d28_abu"]].to_numpy())
for tgt in ["target_end_bcp", "target_auc_bcp", "target_end_abu"]:
    if tgt not in usable or usable[tgt].isna().any():
        continue
    y = usable[tgt].to_numpy()
    if tgt == "target_end_abu":
        continue
    r_mean, _ = loo_rmse(None, y, None)
    r_ridge, _ = loo_rmse(Xbase, y, lambda: Ridge(alpha=1.0))
    r_ridge_bcp, _ = loo_rmse(np.log(usable[["d28_bcp"]].to_numpy()), y, lambda: Ridge(alpha=1.0))
    r_ho = held_history_rmse(Xbase, y, usable["history"])
    gain = 100 * (1 - r_ridge / r_mean)
    say(
        f"{tgt}: LOPO RMSE mean={r_mean:.4f}, ridge(d28 BCP+abu)={r_ridge:.4f} (gain {gain:+.1f} %), "
        f"ridge(d28 BCP only)={r_ridge_bcp:.4f}, held-history RMSE={r_ho:.4f}"
    )
    say(f"   H-R2 criterion (>=10 % over mean, this target): {'met' if gain >= 10 else 'not met'}")
say()


# H-R1: exact permutation over parent-level split of the usable set (history contrast vs control)
def perm_p(a, b):
    pool = np.concatenate([a, b])
    n = len(a)
    obs = abs(a.mean() - b.mean())
    total = hit = 0
    for idx in itertools.combinations(range(len(pool)), n):
        mask = np.zeros(len(pool), bool)
        mask[list(idx)] = True
        total += 1
        if abs(pool[mask].mean() - pool[~mask].mean()) >= obs - 1e-12:
            hit += 1
    return hit / total


for tgt in ["target_end_bcp", "target_auc_bcp"]:
    ctrl = usable.loc[usable["history"] == "Control", tgt].to_numpy()
    for hname in ["35°C Pulses", "25°C pulses"]:
        hv = usable.loc[usable["history"] == hname, tgt].to_numpy()
        if len(hv) and len(ctrl):
            say(
                f"H-R1 {tgt}: {hname} - control = {hv.mean() - ctrl.mean():+.4f} (n={len(hv)} vs {len(ctrl)}), exact p = {perm_p(hv, ctrl):.3f}"
            )
say("Holm correction over the 4 contrasts above is applied in the summary, not hidden.")
(OUT / "renes_rev2_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
