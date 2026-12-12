"""Stroebl rev4 analysis (PROTOCOL_stroebl_rev4.md). Usage: python stroebl_rev4_analysis.py"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
import statsmodels.formula.api as smf

OUT = Path(__file__).parent / "out"
lines = []
def say(m=""):
    print(m); lines.append(str(m))

a = pd.read_csv(OUT / "stroebl_rev4_archives.csv", dtype={"figshare_id": str})
cells = pd.read_csv(OUT / "stroebl_rev2_cells.csv", dtype={"figshare_id": str})[["figshare_id", "stage", "tp_meta", "cell", "n_intermediate_rpt", "serial_tp", "serial_internal"]]
pos = pd.read_csv(OUT / "stroebl_positions.csv", dtype={"figshare_id": str})
d = a.merge(cells.drop(columns=["cell"]), on="figshare_id", how="left").merge(pos, on="figshare_id", how="left")
d["rpt_arm"] = (d["cell"] <= 3).astype(int)
d["mapped"] = d["stage"].notna()
d["loss22"] = 1 - d["Q22_AT_T23_Ah"] / d["Q22_ET_T23_Ah"]
d["vert"] = d["position_raw"].str.extract(r"(top|middle|bottom)", flags=2)[0].str.lower().fillna("NA")
d["horiz"] = d["position_raw"].str.extract(r"(left|right|mittig)", flags=2)[0].str.lower().fillna("NA")
d["grp"] = d["tp_meta"].astype(str) + "_s" + d["stage"].astype(str)
d.to_csv(OUT / "stroebl_rev4_cells.csv", index=False)

say("== Q1 capacity step 22")
say(f"n archives {len(d)}; Q22 ET found {int(d['Q22_ET_T23_Ah'].notna().sum())}, AT found {int(d['Q22_AT_T23_Ah'].notna().sum())}")
say(f"Q22 ET median {d['Q22_ET_T23_Ah'].median():.4f} Ah, AT median {d['Q22_AT_T23_Ah'].median():.4f} Ah; AT<ET in {int((d['loss22']>0).sum())}/{d['loss22'].notna().sum()}")
say(f"blocks per file: ET {d['Q22_ET_T23_nblocks'].value_counts().to_dict()}, AT {d['Q22_AT_T23_nblocks'].value_counts().to_dict()}")
say("")
say("== Q3 elapsed time (AT-ET dates)")
say(f"dates parsed: ET {int(d['date_ET'].notna().sum())}, AT {int(d['date_AT'].notna().sum())}")
for arm, g in d[d.mapped].groupby("rpt_arm"):
    e = g["elapsed_days"].dropna()
    say(f"  arm {'RPT' if arm else 'no-RPT'}: n={len(e)}, median {e.median():.0f} d, IQR {e.quantile(.25):.0f}..{e.quantile(.75):.0f}")
say("")
say("== Throughput per arm (medians)")
for c in ["RPT_Ah_chg", "RPT_Ah_dis", "RPT_Wh_chg", "RPT_Wh_dis", "RPT_hours", "n_RPT_files"]:
    say(f"  {c}: RPT arm {d.loc[(d.rpt_arm==1)&d.mapped, c].median():.2f}; no-RPT arm {d.loc[(d.rpt_arm==0)&d.mapped, c].median():.2f}")
say("  Note: absence of CU files is not absence of recharges; recharges to OCV in no-RPT arm are not observed in data.")
say("")

# HPPC resistance: per archive, per code, median over ET and AT; valid if pulse count equal
h = pd.read_csv(OUT / "stroebl_rev4_hppc.csv", dtype={"figshare_id": str})
hc = h.groupby(["figshare_id", "tag", "code"]).agg(R=("R_ohm", "median"), n=("R_ohm", "size")).reset_index()
w = hc.pivot_table(index=["figshare_id", "code"], columns="tag", values=["R", "n"]).dropna()
w.columns = [f"{a}_{b}" for a, b in w.columns]
w = w.reset_index()
w["valid"] = (w["n_ET_T23"] - w["n_AT_T23"]).abs() <= 1
w["ratio"] = w["R_AT_T23"] / w["R_ET_T23"]
w = w.merge(d[["figshare_id", "rpt_arm", "grp", "vert", "horiz", "mapped"]], on="figshare_id", how="left")
w.to_csv(OUT / "stroebl_rev4_resistance_pairs.csv", index=False)
say("== Q2 resistance (HPPC codes)")
say(f"code-level pairs {len(w)}; valid (pulse counts match ±1) {int(w['valid'].sum())}")
v = w[w["valid"] & w["mapped"]]
ar = v.groupby(["figshare_id", "rpt_arm"])["ratio"].median().reset_index()
for arm, g in ar.groupby("rpt_arm"):
    say(f"  arm {'RPT' if arm else 'no-RPT'}: archives {len(g)}, median R_AT/R_ET {g['ratio'].median():.4f}")
say("")

say("== Q4 loss in identical sample (mapped, Q22 both, position both)")
s = d[d.mapped & d.loss22.notna() & d.position_raw.notna()].copy()
f0 = smf.ols("loss22 ~ C(grp) + rpt_arm", data=s).fit(cov_type="cluster", cov_kwds={"groups": s["grp"].astype("category").cat.codes})
f1 = smf.ols("loss22 ~ C(grp) + rpt_arm + C(vert) + C(horiz)", data=s).fit(cov_type="cluster", cov_kwds={"groups": s["grp"].astype("category").cat.codes})
for nm, f in [("unadjusted", f0), ("position-adjusted", f1)]:
    ci = f.conf_int().loc["rpt_arm"]
    say(f"  {nm}: rpt_arm {f.params['rpt_arm']:+.5f} (95% CI {ci[0]:+.5f}..{ci[1]:+.5f}), n={int(f.nobs)}")
say("")
say("== Q5 cycling vs calendar (exploratory, descriptive): loss22 ~ grp + RPT Ah discharge (RPT arm only)")
r = s[s.rpt_arm == 1]
if len(r) > 10:
    f2 = smf.ols("loss22 ~ C(grp) + RPT_Ah_dis", data=r).fit()
    say(f"  RPT_Ah_dis coefficient {f2.params['RPT_Ah_dis']:+.6f} per Ah (p={f2.pvalues['RPT_Ah_dis']:.3f}), n={int(f2.nobs)}")
(OUT / "stroebl_rev4_analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
