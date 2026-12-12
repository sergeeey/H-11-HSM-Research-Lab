"""Stroebl revision 4 extraction (PROTOCOL_stroebl_rev4.md, written before this run).

Uses the DOCUMENTED step_type codes of the source paper:
  - Table 6: 22 = capacity measurement, CCCV discharge at 1C to 2.5 V, C/20 cutoff (section A)
  - Table 6 + Table 2: HPPC codes c = 100*SOC% + 10*i + k, i in {1,2,3} pulse index, k: 1 = charge pulse start,
    2 = discharge pulse start, 3/4 = pauses. SOC from 5 to 95 %, plus 5011..5034 at 50 %.
  - Table 5: columns run_time, c_vol, c_cur, step_type.
Metadata dates: 'dd.mm.yyyy' or 'dd.mm.yy' (both occur).

Per archive: ET/AT capacity (step 22, Ah), ET/AT HPPC resistance per code (instantaneous |dV/dI| 1 s after the
pulse start, relative to the last sample before the step, accepted only if |dI| > 0.5 A), per-file throughput
split into Ah/Wh charge and discharge, and diagnostic duration, over all RPT files (CU, exCU) and ET/AT files.

Usage: python stroebl_rev4_full.py <stroebl data folder>
Writes out/stroebl_rev4_archives.csv and out/stroebl_rev4_hppc.csv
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


def tsec(s):
    p = s.astype(str).str.split(":", expand=True)
    return (pd.to_numeric(p[0]) * 3600 + pd.to_numeric(p[1]) * 60 + pd.to_numeric(p[2])).to_numpy()


def load(z, name):
    df = pd.read_csv(
        io.BytesIO(z.read(name)),
        usecols=["run_time", "c_vol", "c_cur", "step_type"],
        low_memory=False,
    )
    t = tsec(df["run_time"])
    v = pd.to_numeric(df["c_vol"], errors="coerce").to_numpy()
    i = pd.to_numeric(df["c_cur"], errors="coerce").to_numpy()
    s = pd.to_numeric(df["step_type"], errors="coerce").to_numpy()
    ok = np.isfinite(t) & np.isfinite(v) & np.isfinite(i)
    return t[ok], v[ok], i[ok], s[ok]


def throughput(t, v, i):
    if len(t) < 3:
        return dict(Ah_chg=0.0, Ah_dis=0.0, Wh_chg=0.0, Wh_dis=0.0, hours=0.0)
    ip, im = np.clip(i, 0, None), np.clip(-i, 0, None)
    return dict(
        Ah_chg=float(np.trapezoid(ip, t) / 3600),
        Ah_dis=float(np.trapezoid(im, t) / 3600),
        Wh_chg=float(np.trapezoid(ip * v, t) / 3600),
        Wh_dis=float(np.trapezoid(im * v, t) / 3600),
        hours=float((t[-1] - t[0]) / 3600),
    )


def cap22(t, v, i, s):
    m = s == 22
    if m.sum() < 3:
        return np.nan, 0
    # contiguous blocks of step 22
    idx = np.flatnonzero(m)
    blocks = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    q = 0.0
    for b in blocks:
        q += float(np.trapezoid(-i[b], t[b]) / 3600)
    return q, len(blocks)


def hppc(t, v, i, s):
    rows = []
    prev = None
    k = 0
    n = len(s)
    while k < n:
        c = s[k]
        if c >= 511 and np.isfinite(c):
            code = int(c)
            e = k
            while e < n and s[e] == c:
                e += 1
            kk = code % 10
            if kk in (1, 2) and k >= 1:
                j = k
                while j < n and t[j] - t[k] < 1.0:
                    j += 1
                if j < n:
                    dI = i[j] - i[k - 1]
                    dV = v[j] - v[k - 1]
                    if abs(dI) > 0.5:
                        rows.append(
                            {
                                "code": code,
                                "soc_pct": code // 100,
                                "pulse": (code % 100) // 10,
                                "k": kk,
                                "R_ohm": abs(dV / dI),
                                "dI_A": dI,
                                "dV_V": dV,
                            }
                        )
            k = e
        else:
            k += 1
    return rows


def meta_date(z, tag):
    names = [n for n in z.namelist() if re.search(rf"_{tag}_meta\.txt$", n)]
    if not names:
        return None
    txt = z.read(names[0]).decode("utf-8", "ignore")
    m = re.search(r"Measurement start date:\s*(\d{2}\.\d{2}\.(\d{4}|\d{2}))", txt)
    if not m:
        return None
    fmt = "%d.%m.%Y" if len(m.group(2)) == 4 else "%d.%m.%y"
    return datetime.strptime(m.group(1), fmt)


arch, hp = [], []
for zp in sorted(DATA.glob("*.zip")):
    fid = zp.name.split("_", 1)[0]
    rec = {"figshare_id": fid, "archive": zp.name}
    tp_match = re.search(r"TP_k(\d+)_(\d+)", zp.name)
    rec["tp_name"] = tp_match.group(0) if tp_match else None
    rec["cell"] = int(tp_match.group(2)) if tp_match else None
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        dE, dA = meta_date(z, "ET_T23"), meta_date(z, "AT_T23")
        rec["date_ET"] = dE.date().isoformat() if dE else None
        rec["date_AT"] = dA.date().isoformat() if dA else None
        rec["elapsed_days"] = (dA - dE).days if (dE and dA) else np.nan
        tot = dict(Ah_chg=0.0, Ah_dis=0.0, Wh_chg=0.0, Wh_dis=0.0, hours=0.0)
        n_rpt = 0
        for n in names:
            if not n.endswith(".csv"):
                continue
            if re.search(r"_(CU|exCU)\.csv$", n):
                n_rpt += 1
                t, v, i, s = load(z, n)
                th = throughput(t, v, i)
                for k in tot:
                    tot[k] += th[k]
        rec["n_RPT_files"] = n_rpt
        for k, val in tot.items():
            rec[f"RPT_{k}"] = val
        for tag in ["ET_T23", "AT_T23"]:
            cand = [n for n in names if re.search(rf"_{tag}\.csv$", n)]
            if not cand:
                rec[f"Q22_{tag}_Ah"] = np.nan
                continue
            t, v, i, s = load(z, cand[0])
            q, nb = cap22(t, v, i, s)
            rec[f"Q22_{tag}_Ah"] = q
            rec[f"Q22_{tag}_nblocks"] = nb
            th = throughput(t, v, i)
            for k, val in th.items():
                rec[f"{tag}_{k}"] = val
            for r in hppc(t, v, i, s):
                hp.append({"figshare_id": fid, "tag": tag, **r})
    arch.append(rec)
    print("done", zp.name, flush=True)

pd.DataFrame(arch).to_csv(OUT / "stroebl_rev4_archives.csv", index=False)
pd.DataFrame(hp).to_csv(OUT / "stroebl_rev4_hppc.csv", index=False)
print("archives", len(arch), "hppc rows", len(hp))
