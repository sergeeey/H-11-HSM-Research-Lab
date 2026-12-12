"""Stroebl PFP-E01 rev2 outcome analysis (PROTOCOL_stroebl_rev2.md, written before this run).

Reads out/stroebl_rev2_cells.csv (from stroebl_lvii_rev2.py). Usage: python stroebl_pfp_rev2_analysis.py
Writes out/stroebl_rev2_pairs.csv and out/stroebl_rev2_analysis.txt
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

OUT = Path(__file__).parent / "out"
lines = []


def say(m=""):
    print(m)
    lines.append(str(m))


c = pd.read_csv(OUT / "stroebl_rev2_cells.csv")
say(
    f"archives: {len(c)}; mapped to metadata: {int(c['stage'].notna().sum())}; unmapped: {int(c['stage'].isna().sum())}"
)
unm = c[c["stage"].isna()][["archive", "serial_internal"]]
say("unmapped archives (metadata inconsistency, excluded):")
say(unm.to_string(index=False))
say("")

m = c[c["stage"].notna()].copy()
m["loss"] = 1 - m["Q_AT_Ah"] / m["Q_ET_Ah"]
m["rpt_arm"] = m["n_intermediate_rpt"] > 0
say("arm check: RPT arm (n_intermediate_rpt>0) vs cell number:")
say(pd.crosstab(m["cell"], m["rpt_arm"]).to_string())
say("")
say(
    f"loss summary (all mapped): median {m['loss'].median():+.4f}, IQR {m['loss'].quantile(0.25):+.4f}..{m['loss'].quantile(0.75):+.4f}, "
    f"negative (AT > ET) in {int((m['loss'] < 0).sum())} of {m['loss'].notna().sum()}"
)
bad = m[m["loss"] < 0]
say(f"cells with AT > ET (capacity increase, validity concern): {len(bad)}")
say("")

# Pairs: within TP (tp_meta + stage), RPT arm mean loss vs no-RPT arm mean loss
m["group"] = m["tp_meta"].astype(str) + "_s" + m["stage"].astype(str)
g = m.groupby(["group", "rpt_arm"])["loss"].mean().unstack()
g = g.dropna()
g["diff_rpt_minus_none"] = g[True] - g[False]
g.to_csv(OUT / "stroebl_rev2_pairs.csv")
say(f"TP-stage groups with both arms: {len(g)} (of {m['group'].nunique()})")
d = g["diff_rpt_minus_none"].to_numpy()
if len(d):
    say(
        f"difference RPT - no-RPT (loss, fraction): median {np.median(d):+.5f}, mean {d.mean():+.5f}, "
        f"RPT larger in {int((d > 0).sum())}/{len(d)}"
    )
    try:
        p_w = wilcoxon(d).pvalue
    except ValueError:
        p_w = np.nan
    p_s = binomtest(int((d > 0).sum()), len(d), 0.5).pvalue
    say(f"sign test p = {p_s:.4f}; Wilcoxon p = {p_w:.4f}")
    say(
        f"H-S1 (RPT increase loss): {'met' if ((d > 0).sum() >= 2 / 3 * len(d) and np.median(d) >= 0.005 and p_s <= 0.05) else 'not met'} "
        f"(rule: >=2/3 groups positive, median >= 0.5 pp, sign p <= 0.05)"
    )
    ci = np.percentile(np.random.default_rng(1).choice(d, (5000, len(d))).mean(1), [2.5, 97.5])
    say(
        f"H-S0 (equivalence |diff| < 0.5 pp): bootstrap 95% CI of mean diff = [{ci[0]:+.5f}, {ci[1]:+.5f}] -> "
        f"{'within 0.5 pp' if max(abs(ci)) < 0.005 else 'not within 0.5 pp'}"
    )
say("")
# baseline models (protocol): (a) no-exposure mean; (b) regression on T and SOC, both without exposure
from numpy.linalg import lstsq

Xs = np.column_stack(
    [np.ones(len(m)), m["amb_temp_tp"].astype(float), m["soc_max_tp"].astype(float)]
)
ok = m["loss"].notna().to_numpy()
beta, *_ = lstsq(Xs[ok], m.loc[ok, "loss"].to_numpy(), rcond=None)
pred = Xs @ beta
r2 = 1 - np.sum((m.loc[ok, "loss"] - pred[ok]) ** 2) / np.sum(
    (m.loc[ok, "loss"] - m.loc[ok, "loss"].mean()) ** 2
)
say(
    f"baseline regression loss ~ T + SOC (no exposure): R^2 = {r2:.3f}, coefficients {np.round(beta, 5).tolist()}"
)
say("Extra check, exposure-adjusted: adding rpt_arm to the regression (descriptive, not protocol).")
Xe = np.column_stack([Xs, m["rpt_arm"].astype(float)])
b2, *_ = lstsq(Xe[ok], m.loc[ok, "loss"].to_numpy(), rcond=None)
say(f"  coefficient on rpt_arm = {b2[-1]:+.5f} (fraction loss)")
m.to_csv(OUT / "stroebl_rev2_mapped_cells.csv", index=False)
(OUT / "stroebl_rev2_analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
