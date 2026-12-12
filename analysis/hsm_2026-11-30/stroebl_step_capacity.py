"""Stroebl: capacity extracted by the ORIGINAL RPT algorithm order (Table 1 of Sci. Data 10.1038/s41597-024-03859-z).

Table 1 steps used: 4 = Charge CCCV I=C/2 to Umax (ends at |I|<C/20); 6 = Discharge CCCV I=1C to Umin
(ends at |I|<C/20) -> this 1C CCCV discharge is the capacity measurement. Step 9 (CC C/20 to Umin) is the
pOCV slow discharge, NOT the capacity. This script selects step 6 by protocol order and current level,
before any comparison with the outcome (protocol rev3, written in PROTOCOL_stroebl_rev3.md).

Usage: python stroebl_step_capacity.py <stroebl data folder>
Writes out/stroebl_step6_capacity.csv
"""

import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(sys.argv[1]) / "kid"
OUT = Path(__file__).parent / "out"
OUT.mkdir(parents=True, exist_ok=True)


def hms(s):
    p = s.astype(str).str.split(":", expand=True)
    return (pd.to_numeric(p[0]) * 3600 + pd.to_numeric(p[1]) * 60 + pd.to_numeric(p[2])).to_numpy()


def segments(df):
    t = hms(df["run_time"])
    i = pd.to_numeric(df["c_cur"], errors="coerce").to_numpy()
    ok = np.isfinite(t) & np.isfinite(i)
    t, i = t[ok], i[ok]
    sign = np.sign(i)
    segs = []
    k = 0
    n = len(i)
    while k < n:
        if sign[k] == 0:
            k += 1
            continue
        s = k
        while k < n and sign[k] == sign[s]:
            k += 1
        e = k
        if e - s >= 3:
            segs.append(
                {
                    "kind": "dis" if sign[s] < 0 else "chg",
                    "t0": t[s],
                    "t1": t[e - 1],
                    "dur_h": (t[e - 1] - t[s]) / 3600,
                    "Ah": float(np.trapezoid(np.abs(i[s:e]), t[s:e]) / 3600),
                    "mean_A": float(np.mean(np.abs(i[s:e]))),
                    "Wh": float(np.trapezoid(np.abs(i[s:e]) * 1, t[s:e]) / 3600),
                }
            )
    return segs


def step6(segs, C_Ah):
    """Discharge at ~1C after a charge at ~C/2 (step 4 -> step 6). Returns (Ah, dur_h, index) or NaN."""
    C = C_Ah
    for a, s in enumerate(segs):
        if s["kind"] == "chg" and abs(s["mean_A"] - C / 2) < 0.25 * C / 2 and s["dur_h"] > 0.5:
            for b in range(a + 1, len(segs)):
                d = segs[b]
                if d["kind"] == "dis" and abs(d["mean_A"] - C) < 0.3 * C and d["dur_h"] > 0.5:
                    return d["Ah"], d["dur_h"], b
            return np.nan, np.nan, -1
    return np.nan, np.nan, -1


rows = []
for zp in sorted(DATA.glob("*.zip")):
    fid = zp.name.split("_", 1)[0]
    with zipfile.ZipFile(zp) as z:
        for tag in ["ET_T23", "AT_T23"]:
            names = [n for n in z.namelist() if re.search(rf"_{tag}\.csv$", n)]
            if not names:
                rows.append(
                    {"figshare_id": fid, "archive": zp.name, "tag": tag, "status": "missing"}
                )
                continue
            df = pd.read_csv(
                io.BytesIO(z.read(names[0])),
                usecols=["run_time", "c_vol", "c_cur"],
                low_memory=False,
            )
            segs = segments(df)
            # C from the largest-Ah discharge of the file that lasts >= 10 h (C/20 pOCV) -> C ~ 20 * I
            longs = [s for s in segs if s["kind"] == "dis" and s["dur_h"] >= 10]
            C_Ah = max((s["Ah"] for s in longs), default=np.nan)
            C_Ah = C_Ah if np.isfinite(C_Ah) else np.nan
            q6, d6, idx = step6(segs, C_Ah) if np.isfinite(C_Ah) else (np.nan, np.nan, -1)
            rows.append(
                {
                    "figshare_id": fid,
                    "archive": zp.name,
                    "tag": tag,
                    "n_segments": len(segs),
                    "C_Ah_from_C20": C_Ah,
                    "Q_step6_Ah": q6,
                    "dur_step6_h": d6,
                    "step6_index": idx,
                    "status": "ok" if np.isfinite(q6) else "no_step6",
                }
            )
out = pd.DataFrame(rows)
out.to_csv(OUT / "stroebl_step6_capacity.csv", index=False)
print(out.groupby("tag")["status"].value_counts().to_string())
print(out.groupby("tag")["Q_step6_Ah"].describe().round(4).to_string())
