"""Diagnostic (audit of the capacity extraction): list all discharge segments in ET_T23 and AT_T23
for a few archives, so the 'AT > ET' pattern can be traced to a method artefact or a real change.
Usage: python stroebl_capacity_diag.py <stroebl data folder> <figshare_id_prefix> [more ids...]
"""

import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(sys.argv[1]) / "kid"
ids = sys.argv[2:]


def hms(s):
    p = s.astype(str).str.split(":", expand=True)
    return (pd.to_numeric(p[0]) * 3600 + pd.to_numeric(p[1]) * 60 + pd.to_numeric(p[2])).to_numpy()


def segments(df):
    t = hms(df["run_time"])
    i = pd.to_numeric(df["c_cur"], errors="coerce").to_numpy()
    v = pd.to_numeric(df["c_vol"], errors="coerce").to_numpy()
    ok = np.isfinite(t) & np.isfinite(i)
    t, i, v = t[ok], i[ok], v[ok]
    neg = i < 0
    edges = np.flatnonzero(np.diff(np.concatenate([[0], neg.astype(int), [0]])))
    out = []
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < 3:
            continue
        dur = (t[b - 1] - t[a]) / 3600
        ah = np.trapezoid(-i[a:b], t[a:b]) / 3600
        out.append(
            (
                round(dur, 3),
                round(ah, 4),
                round(float(np.mean(-i[a:b])), 4),
                round(float(v[a]), 3),
                round(float(v[b - 1]), 3),
            )
        )
    return out


for pref in ids:
    zp = [p for p in DATA.glob("*.zip") if p.name.startswith(pref)][0]
    print("==", zp.name)
    with zipfile.ZipFile(zp) as z:
        for tag in ["ET_T23", "AT_T23"]:
            names = [n for n in z.namelist() if re.search(rf"_{tag}\.csv$", n)]
            if not names:
                print(tag, "missing")
                continue
            df = pd.read_csv(
                io.BytesIO(z.read(names[0])),
                usecols=["run_time", "c_vol", "c_cur"],
                low_memory=False,
            )
            segs = segments(df)
            print(tag, "n_discharge_segments", len(segs))
            for s in segs[:8]:
                print("   dur_h, Ah, mean_A, V_start, V_end =", s)
