"""Stroebl PFP-E01 rev2 (LVIII, corrected exposure): intermediate RPT (CU/exCU) vs none, matched by test point.

Protocol: PROTOCOL_stroebl_rev2.md (written before this run).
Reads only the per-cell archives downloaded by id (data/handoff_2026-11-29/stroebl/kid/*.zip),
streams the ET_T23 and AT_T23 members, and counts intermediate RPT files per archive.

Usage: python stroebl_lvii_rev2.py <stroebl data folder>
Writes out/stroebl_rev2_cells.csv and out/stroebl_rev2_results.txt
"""

import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(sys.argv[1])
META = pd.read_csv(DATA / "experiments_meta.csv")
OUT = Path(__file__).parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
lines = []


def say(m=""):
    print(m)
    lines.append(str(m))


def hms_to_s(s: pd.Series) -> np.ndarray:
    parts = s.astype(str).str.split(":", expand=True)
    h = pd.to_numeric(parts[0], errors="coerce")
    m = pd.to_numeric(parts[1], errors="coerce")
    sec = pd.to_numeric(parts[2], errors="coerce")
    return (h * 3600 + m * 60 + sec).to_numpy()


def capacity_slow_discharge(df: pd.DataFrame):
    """REVISION 2b (diagnostic, see REVISIONS_LXIV.md): reference capacity = the LONGEST contiguous
    discharge (c_cur<0) segment, required to last >= 10 h (slow C/20-type capacity test).
    The first-segment-of->=1h rule (rev 2a) picked different segments in ET and AT files
    (1.0 h fast discharge vs 20 h slow discharge) and produced AT > ET in most cells."""
    t = hms_to_s(df["run_time"])
    i = pd.to_numeric(df["c_cur"], errors="coerce").to_numpy()
    ok = np.isfinite(t) & np.isfinite(i)
    t, i = t[ok], i[ok]
    neg = i < 0
    if not neg.any():
        return np.nan, 0.0, 0
    edges = np.flatnonzero(np.diff(np.concatenate([[0], neg.astype(int), [0]])))
    segs = list(zip(edges[::2], edges[1::2]))
    best = None
    for a, b in segs:
        dur = t[b - 1] - t[a]
        if dur >= 10 * 3600 and (best is None or dur > best[2]):
            best = (a, b, dur)
    if best is None:
        return np.nan, 0.0, len(segs)
    a, b, dur = best
    q_ah = float(np.trapezoid(-i[a:b], t[a:b]) / 3600.0)
    return q_ah, float(dur / 3600.0), len(segs)


def first_discharge_capacity(df: pd.DataFrame):
    """Ah of the first contiguous discharge segment (c_cur<0) lasting >= 1 h (rev 2a, superseded)."""
    t = hms_to_s(df["run_time"])
    i = pd.to_numeric(df["c_cur"], errors="coerce").to_numpy()
    ok = np.isfinite(t) & np.isfinite(i)
    t, i = t[ok], i[ok]
    neg = i < 0
    if not neg.any():
        return np.nan, 0.0, 0
    # segment boundaries
    edges = np.flatnonzero(np.diff(np.concatenate([[0], neg.astype(int), [0]])))
    segs = list(zip(edges[::2], edges[1::2]))
    for a, b in segs:
        dur = t[b - 1] - t[a]
        if dur >= 3600:
            tt, ii = t[a:b], -i[a:b]
            q_ah = float(np.trapezoid(ii, tt) / 3600.0)
            return q_ah, float(dur / 3600.0), len(segs)
    return np.nan, 0.0, len(segs)


def read_member(z: zipfile.ZipFile, pattern: str):
    names = [n for n in z.namelist() if re.search(pattern, n) and n.endswith(".csv")]
    if not names:
        return None
    with z.open(names[0]) as f:
        return pd.read_csv(io.BytesIO(f.read()), usecols=["run_time", "c_cur"], low_memory=False)


rows = []
for zp in sorted((DATA / "kid").glob("*.zip")):
    fid, name = zp.name.split("_", 1)
    m = re.match(r"TP_(k\d+)_(\d+)\.zip", name)
    tp, cell = m.group(1), int(m.group(2))
    with zipfile.ZipFile(zp) as z:
        inner = [n for n in z.namelist() if n.endswith(".csv")]
        n_cu = sum(1 for n in inner if re.search(r"_\d+_(CU|exCU)\.csv$", n))
        n_et = sum(1 for n in inner if re.search(r"_ET_T\d+\.csv$", n))
        n_at = sum(1 for n in inner if re.search(r"_AT_T\d+\.csv$", n))
        serial = None
        lab = None
        for n in z.namelist():
            if n.endswith("_meta.txt"):
                txt = z.read(n).decode("utf-8", "ignore")
                ml = re.search(r"Laboratory identifier:\s*(\w+)", txt)
                mm = re.search(r"Internal cell serial:\s*(\S+)", txt)
                if mm:
                    lab = ml.group(1) if ml else None
                    serial = mm.group(1).strip()
                    break
        # WHY: SIE archives store a bare number ("039") while experiments_meta uses "S039";
        # INT/HM serials already carry their prefix. serial_internal is not unique across labs,
        # so the merge key is (normalised serial, TP name), see merge below.
        if serial is not None and re.fullmatch(r"\d+", serial) and lab == "SIE":
            serial = (
                serial  # META stores stage-1 SIE as S### and stage-2 SIE as bare ### (verified)
            )
        et = read_member(z, r"_ET_T23\.csv$")
        at = read_member(z, r"_AT_T23\.csv$")
    q_et, d_et, _ = capacity_slow_discharge(et) if et is not None else (np.nan, 0.0, 0)
    q_at, d_at, _ = capacity_slow_discharge(at) if at is not None else (np.nan, 0.0, 0)
    rows.append(
        {
            "figshare_id": fid,
            "archive": name,
            "serial": serial,
            "tp": tp,
            "cell": cell,
            "n_intermediate_rpt": n_cu,
            "n_ET_files": n_et,
            "n_AT_files": n_at,
            "Q_ET_Ah": q_et,
            "Q_AT_Ah": q_at,
            "dur_ET_h": d_et,
            "dur_AT_h": d_at,
        }
    )
    print(
        "done",
        name,
        serial,
        round(q_et, 4) if np.isfinite(q_et) else q_et,
        round(q_at, 4) if np.isfinite(q_at) else q_at,
        flush=True,
    )

cells = pd.DataFrame(rows).rename(columns={"serial": "serial_internal"})
cells["serial_tp"] = cells["archive"].str.replace(".zip", "", regex=False)
META = META.rename(columns={"serial": "serial_tp"})
cells = cells.merge(
    META[
        [
            "serial_tp",
            "serial_internal",
            "stage",
            "type",
            "tp",
            "cell",
            "sampling",
            "soc_max_tp",
            "amb_temp_tp",
        ]
    ].rename(columns={"tp": "tp_meta", "cell": "cell_meta"}),
    on=["serial_internal", "serial_tp"],
    how="left",
)
cells.to_csv(OUT / "stroebl_rev2_cells.csv", index=False)
say(f"archives parsed: {len(cells)}; with serial mapped: {int(cells['stage'].notna().sum())}")
say("intermediate RPT counts by cell number (archive suffix):")
say(
    cells.groupby("cell")["n_intermediate_rpt"]
    .describe()[["mean", "min", "max"]]
    .round(2)
    .to_string()
)
(OUT / "stroebl_rev2_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
