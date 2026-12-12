"""Stroebl: chamber position as a confounder of the RPT-arm contrast (added after audit; declared as a revision).

Reads the 'Position within climate chamber' line from each archive's ET_T23 meta file, merges with the
capacity table, and fits loss ~ group (TP x stage fixed effects) + rpt_arm (+ position). Writes
out/stroebl_position_check.txt.
Usage: python stroebl_position_check.py <stroebl data folder>
"""

import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

DATA = Path(sys.argv[1]) / "kid"
OUT = Path(__file__).parent / "out"
mapped = pd.read_csv(OUT / "stroebl_rev2_mapped_cells.csv")
rows = []
for z in sorted(DATA.glob("*.zip")):
    fid = z.name.split("_", 1)[0]
    with zipfile.ZipFile(z) as zf:
        meta = [n for n in zf.namelist() if n.endswith("_ET_T23_meta.txt")]
        pos = None
        if meta:
            txt = zf.read(meta[0]).decode("utf-8", "ignore")
            mm = re.search(r"Position within climate chamber:\s*(.+)", txt)
            pos = mm.group(1).strip() if mm else None
    rows.append({"figshare_id": int(fid), "position_raw": pos})
pos = pd.DataFrame(rows)
pos.to_csv(OUT / "stroebl_positions.csv", index=False)
d = mapped.merge(pos, on="figshare_id", how="left")
d["vert"] = d["position_raw"].str.extract(r"(top|middle|bottom)", flags=re.I)[0].str.lower()
d["horiz"] = d["position_raw"].str.extract(r"(left|right|mittig)", flags=re.I)[0].str.lower()
d["group"] = d["tp_meta"].astype(str) + "_s" + d["stage"].astype(str)
d = d.dropna(subset=["loss"]).copy()
d["rpt_arm"] = (d["n_intermediate_rpt"] > 0).astype(int)
lines = []


def say(m=""):
    print(m)
    lines.append(str(m))


say(
    f"cells with loss and position: {len(d)}; positions missing: {int(d['position_raw'].isna().sum())}"
)
say(pd.crosstab(d["rpt_arm"], d["vert"].fillna("NA")).to_string())
say(pd.crosstab(d["rpt_arm"], d["horiz"].fillna("NA")).to_string())
say("")
for f, sub in [("loss ~ C(group) + rpt_arm", d), ("loss ~ C(group) + rpt_arm + C(vert) + C(horiz)", d.dropna(subset=["vert", "horiz"]))]:
    sub = sub.copy()
    fit = smf.ols(f, data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub["group"].astype("category").cat.codes})
    ci = fit.conf_int().loc["rpt_arm"]
    say(f"{f}: rpt_arm = {fit.params["rpt_arm"]:+.5f} (95% CI {ci[0]:+.5f}..{ci[1]:+.5f}), n={int(fit.nobs)}")
(OUT / "stroebl_position_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
