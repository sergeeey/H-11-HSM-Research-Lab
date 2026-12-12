"""Stroebl rev3 analysis (PROTOCOL_stroebl_rev3.md). Joins step-6 capacity (ET, AT) with archive-level
metadata/throughput/resistance (stroebl_rev3_archives.csv) and the cell mapping (stroebl_rev2_cells.csv).

Usage: python stroebl_rev3_analysis.py   (needs out/stroebl_rev3_archives.csv from stroebl_rev3_full.py)
Writes out/stroebl_rev3_cells.csv and out/stroebl_rev3_analysis.txt
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import binomtest, wilcoxon

OUT = Path(__file__).parent / "out"
lines = []


def say(m=""):
    print(m)
    lines.append(str(m))


cap = pd.read_csv(OUT / "stroebl_step6_capacity.csv", dtype={"figshare_id": str})
cap_w = cap.pivot_table(
    index="figshare_id", columns="tag", values="Q_step6_Ah", aggfunc="first"
).reset_index()
cap_w.columns.name = None
cap_w = cap_w.rename(columns={"ET_T23": "Q6_ET", "AT_T23": "Q6_AT"})
cells = pd.read_csv(OUT / "stroebl_rev2_cells.csv", dtype={"figshare_id": str})
d = cells.merge(cap_w, on="figshare_id", how="left")
if (OUT / "stroebl_rev3_archives.csv").exists():
    arc = pd.read_csv(OUT / "stroebl_rev3_archives.csv", dtype={"figshare_id": str})
    d = d.merge(arc.drop(columns=["archive"]), on="figshare_id", how="left")
else:
    say("stroebl_rev3_archives.csv not yet available: throughput/date/resistance columns absent")
d["loss6"] = 1 - d["Q6_AT"] / d["Q6_ET"]
d["rpt_arm"] = (d["n_intermediate_rpt"] > 0).astype(int)
d["mapped"] = d["stage"].notna()
if (OUT / "stroebl_positions.csv").exists():
    d = d.merge(pd.read_csv(OUT / "stroebl_positions.csv", dtype={"figshare_id": str}).assign(figshare_id=lambda x: x["figshare_id"].astype(str)), on="figshare_id", how="left")
d.to_csv(OUT / "stroebl_rev3_cells.csv", index=False)

say("== P1 capacity protocol check (step 6 = 1C CCCV discharge after C/2 charge)")
say(
    f"archives with step-6 capacity: ET {int(cap[(cap.tag == 'ET_T23') & (cap.status == 'ok')].shape[0])}/132, "
    f"AT {int(cap[(cap.tag == 'AT_T23') & (cap.status == 'ok')].shape[0])}/132"
)
say(f"Q6 ET median {cap_w['Q6_ET'].median():.4f} Ah, AT median {cap_w['Q6_AT'].median():.4f} Ah")
say(f"AT < ET in {int((cap_w['Q6_AT'] < cap_w['Q6_ET']).sum())}/{len(cap_w)} archives")
say("")

say("== P2 unmapped archives (metadata inconsistency)")
um = d[~d["mapped"]]
say(
    f"unmapped: {len(um)}; arms: {um['rpt_arm'].value_counts().to_dict()}; cells: {sorted(um['cell'].unique().tolist())}"
)
say("")

m = d[d["mapped"] & d["loss6"].notna()].copy()
say(f"== mapped with step-6 loss: {len(m)}")
say(
    f"loss6 median {m['loss6'].median():+.4f}, IQR {m['loss6'].quantile(0.25):+.4f}..{m['loss6'].quantile(0.75):+.4f}"
)
g = (
    m.assign(group=m["tp_meta"].astype(str) + "_s" + m["stage"].astype(str))
    .groupby(["group", "rpt_arm"])["loss6"]
    .mean()
    .unstack()
    .dropna()
)
g["diff"] = g[1] - g[0]
dd = g["diff"].to_numpy()
say(
    f"groups with both arms: {len(g)}; diff median {np.median(dd):+.5f}, mean {dd.mean():+.5f}, positive {int((dd > 0).sum())}/{len(dd)}"
)
say(
    f"sign test p = {binomtest(int((dd > 0).sum()), len(dd), 0.5).pvalue:.4f}; Wilcoxon p = {wilcoxon(dd).pvalue:.4f}"
)
ci = np.percentile(np.random.default_rng(7).choice(dd, (5000, len(dd))).mean(1), [2.5, 97.5])
say(f"bootstrap 95% CI of mean diff: {ci[0]:+.5f} .. {ci[1]:+.5f}")
say("")

say("== P5 same-sample adjusted vs unadjusted (cells with position and loss)")
if "position_raw" not in m.columns:
    say(
        "position not in table: run stroebl_position_check.py output (out/stroebl_position_check.txt) or extend this script"
    )
else:
    s = m.dropna(subset=["position_raw"]).copy()
    s["vert"] = (
        s["position_raw"].str.extract(r"(top|middle|bottom)", flags=2)[0].str.lower().fillna("NA")
    )
    s["horiz"] = (
        s["position_raw"].str.extract(r"(left|right|mittig)", flags=2)[0].str.lower().fillna("NA")
    )
    s["grp"] = s["tp_meta"].astype(str) + "_s" + s["stage"].astype(str)
    f0 = smf.ols("loss6 ~ C(grp) + rpt_arm", data=s).fit(
        cov_type="cluster", cov_kwds={"groups": s["grp"].astype("category").cat.codes}
    )
    f1 = smf.ols("loss6 ~ C(grp) + rpt_arm + C(vert) + C(horiz)", data=s).fit(
        cov_type="cluster", cov_kwds={"groups": s["grp"].astype("category").cat.codes}
    )
    for nm, f in [("unadjusted (same sample)", f0), ("position-adjusted (same sample)", f1)]:
        ci_ = f.conf_int().loc["rpt_arm"]
        say(
            f"{nm}: rpt_arm = {f.params['rpt_arm']:+.5f} (95% CI {ci_[0]:+.5f}..{ci_[1]:+.5f}), n={int(f.nobs)}"
        )
say("")
(OUT / "stroebl_rev3_analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
