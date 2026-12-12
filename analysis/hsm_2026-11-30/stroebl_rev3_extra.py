"""Stroebl rev3 extras: elapsed time, RPT throughput, HPPC-type resistance validity, by arm (same sample).
Usage: python stroebl_rev3_extra.py   (reads out/stroebl_rev3_cells.csv, out/stroebl_rev3_archives.csv)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

OUT = Path(__file__).parent / "out"
lines = []


def say(m=""):
    print(m)
    lines.append(str(m))


cells = pd.read_csv(OUT / "stroebl_rev3_cells.csv", dtype={"figshare_id": str})
arc = pd.read_csv(OUT / "stroebl_rev3_archives.csv", dtype={"figshare_id": str})
d = cells.merge(arc.drop(columns=["archive"]), on="figshare_id", how="left", suffixes=("", "_arc"))
m = d[d["mapped"] & d["loss6"].notna()].copy()
say(
    f"sample (mapped, loss6): {len(m)}; arm RPT {int(m.rpt_arm.sum())}, no-RPT {int((1 - m.rpt_arm).sum())}"
)
say("")
say("== P3 elapsed calendar time (AT date - ET date), days")
for a, g in m.groupby("rpt_arm"):
    say(
        f"  arm {'RPT' if a else 'no-RPT'}: median {g['elapsed_days'].median():.0f} d, IQR {g['elapsed_days'].quantile(0.25):.0f}..{g['elapsed_days'].quantile(0.75):.0f}, n={len(g)}"
    )
u = mannwhitneyu(m.loc[m.rpt_arm == 1, "elapsed_days"], m.loc[m.rpt_arm == 0, "elapsed_days"])
say(f"  Mann-Whitney p = {u.pvalue:.4f}")
say("")
say("== P4 RPT throughput (all CU/exCU files of the archive) and recharge proxy")
for a, g in m.groupby("rpt_arm"):
    say(
        f"  arm {'RPT' if a else 'no-RPT'}: RPT files median {g['n_RPT_files'].median():.0f}, "
        f"Ah discharge median {g['RPT_Ah_discharge'].median():.2f}, Wh median {g['RPT_Wh_abs'].median():.1f}, "
        f"RPT hours median {g['RPT_hours'].median():.1f}"
    )
say(
    "  recharges to reference OCV (no-RPT arm) are described in the paper but have no data files: not counted."
)
say("")
say("== P6 resistance validity (pulse counts ET vs AT must match within 1)")
ok = m["R_ET_T23_npulse"].sub(m["R_AT_T23_npulse"]).abs() <= 1
say(
    f"  archives with matching pulse counts: {int(ok.sum())}/{len(m)} (ET npulse median {m['R_ET_T23_npulse'].median():.0f}, AT {m['R_AT_T23_npulse'].median():.0f})"
)
say(
    "  resistance by this step-detector is NOT validated: pulse counts are far from HPPC design (Table 2) in most archives."
)
say("  -> R analysis marked BLOCKED pending exact HPPC step identification from Table 2.")
(OUT / "stroebl_rev3_extra.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
