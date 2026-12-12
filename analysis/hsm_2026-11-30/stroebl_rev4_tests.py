"""Rank tests added to rev4 analysis: elapsed time and resistance ratio by arm (Mann-Whitney, descriptive)."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
OUT = Path(__file__).parent / "out"
d = pd.read_csv(OUT / "stroebl_rev4_cells.csv", dtype={"figshare_id": str})
m = d[d.mapped]
a, b = m[m.rpt_arm==1]["elapsed_days"].dropna(), m[m.rpt_arm==0]["elapsed_days"].dropna()
print(f"elapsed days MWU p={mannwhitneyu(a,b).pvalue:.4g}; diff of medians {b.median()-a.median():+.0f} d (no-RPT minus RPT)")
r = pd.read_csv(OUT / "stroebl_rev4_resistance_pairs.csv", dtype={"figshare_id": str})
r = r[r.valid & r.mapped].groupby(["figshare_id","rpt_arm"])["ratio"].median().reset_index()
x, y = r[r.rpt_arm==1]["ratio"], r[r.rpt_arm==0]["ratio"]
print(f"R_AT/R_ET MWU p={mannwhitneyu(x,y).pvalue:.4g}; medians RPT {x.median():.4f} vs no-RPT {y.median():.4f}")
