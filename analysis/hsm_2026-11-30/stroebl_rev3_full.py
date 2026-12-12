"""Stroebl rev3 per-archive extraction (PROTOCOL_stroebl_rev3.md, written before this run):
  - ET/AT dates (meta.txt 'Measurement start date') -> elapsed calendar days
  - RPT throughput: total discharge/charge Ah and Wh over ALL intermediate RPT files (CU/exCU) of the archive,
    number of RPT files, number of charge segments at ~C/2 (CCCV recharge proxy in the RPT files)
  - HPPC-type resistance from current steps in ET_T23 and AT_T23: R = |dV / dI| at 1 s after each
    rest-to-pulse step (first 1 s), median per file and pulse count
Usage: python stroebl_rev3_full.py <stroebl data folder>
Writes out/stroebl_rev3_archives.csv
"""

import io
import re
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(sys.argv[1]) / "kid"
OUT = Path(__file__).parent / "out"
OUT.mkdir(parents=True, exist_ok=True)


def hms(s):
    p = s.astype(str).str.split(":", expand=True)
    return (pd.to_numeric(p[0]) * 3600 + pd.to_numeric(p[1]) * 60 + pd.to_numeric(p[2])).to_numpy()


def read_csv_member(z, name):
    return pd.read_csv(
        io.BytesIO(z.read(name)), usecols=["run_time", "c_vol", "c_cur"], low_memory=False
    )


def throughput(df):
    t = hms(df["run_time"])
    i = pd.to_numeric(df["c_cur"], errors="coerce").to_numpy()
    v = pd.to_numeric(df["c_vol"], errors="coerce").to_numpy()
    ok = np.isfinite(t) & np.isfinite(i) & np.isfinite(v)
    t, i, v = t[ok], i[ok], v[ok]
    if len(t) < 3:
        return 0.0, 0.0, 0.0, 0.0
    ah_d = np.trapezoid(np.clip(-i, 0, None), t) / 3600
    ah_c = np.trapezoid(np.clip(i, 0, None), t) / 3600
    wh = np.trapezoid(np.abs(i * v), t) / 3600
    return float(ah_d), float(ah_c), float(wh), float(t[-1] - t[0]) / 3600


def hppc_resistance(df):
    """R = |dV|/|dI| at the first second after each step from |I|<0.05 A to |I|>0.5 A."""
    t = hms(df["run_time"])
    i = pd.to_numeric(df["c_cur"], errors="coerce").to_numpy()
    v = pd.to_numeric(df["c_vol"], errors="coerce").to_numpy()
    ok = np.isfinite(t) & np.isfinite(i) & np.isfinite(v)
    t, i, v = t[ok], i[ok], v[ok]
    Rs = []
    for k in range(1, len(i) - 1):
        if abs(i[k - 1]) < 0.05 and abs(i[k]) > 0.5:
            j = k
            while j < len(t) and t[j] - t[k] < 1.0:
                j += 1
            if j >= len(t):
                continue
            dI = i[j] - i[k - 1]
            dV = v[j] - v[k - 1]
            if abs(dI) > 0.5:
                Rs.append(abs(dV / dI))
    return (float(np.median(Rs)) if Rs else np.nan), len(Rs)


def meta_date(z, tag):
    names = [n for n in z.namelist() if re.search(rf"_{tag}_meta\.txt$", n)]
    if not names:
        return None
    txt = z.read(names[0]).decode("utf-8", "ignore")
    m = re.search(r"Measurement start date:\s*(\d{2}\.\d{2}\.\d{4})", txt)
    return datetime.strptime(m.group(1), "%d.%m.%Y") if m else None


rows = []
for zp in sorted(DATA.glob("*.zip")):
    fid = zp.name.split("_", 1)[0]
    rec = {"figshare_id": fid, "archive": zp.name}
    with zipfile.ZipFile(zp) as z:
        inner = z.namelist()
        d_et = meta_date(z, "ET_T23")
        d_at = meta_date(z, "AT_T23")
        rec["date_ET"] = d_et.date().isoformat() if d_et else None
        rec["date_AT"] = d_at.date().isoformat() if d_at else None
        rec["elapsed_days"] = (d_at - d_et).days if (d_et and d_at) else np.nan
        ah_d = ah_c = wh = hrs = 0.0
        n_rpt = 0
        n_crate_chg = 0
        for n in inner:
            if not n.endswith(".csv"):
                continue
            if re.search(r"_(CU|exCU)\.csv$", n):
                n_rpt += 1
                df = read_csv_member(z, n)
                a, b, c, h = throughput(df)
                ah_d += a
                ah_c += b
                wh += c
                hrs += h
        rec["n_RPT_files"] = n_rpt
        rec["RPT_Ah_discharge"] = ah_d
        rec["RPT_Ah_charge"] = ah_c
        rec["RPT_Wh_abs"] = wh
        rec["RPT_hours"] = hrs
        for tag in ["ET_T23", "AT_T23"]:
            names = [n for n in inner if re.search(rf"_{tag}\.csv$", n)]
            if names:
                df = read_csv_member(z, names[0])
                R, npulse = hppc_resistance(df)
                rec[f"R_{tag}_median_ohm"] = R
                rec[f"R_{tag}_npulse"] = npulse
                a, b, c, h = throughput(df)
                rec[f"Wh_{tag}"] = c
    rows.append(rec)
    print("done", zp.name, flush=True)

out = pd.DataFrame(rows)
out.to_csv(OUT / "stroebl_rev3_archives.csv", index=False)
print(out.describe().T.round(4).to_string())
