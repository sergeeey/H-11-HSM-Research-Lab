"""Fragments v2 (responds to atlas LXVIII / E19): raw rows WITH step_type, around every step-22 block
and around the first HPPC pulse of each code, for 3 archives with source IDs. Small, no full archives.
Usage: python make_fragments_v2.py <stroebl data folder>
"""
import io, re, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd

DATA = Path(sys.argv[1]) / "kid"
OUT = Path(__file__).parent / "out" / "fragments_v2"
OUT.mkdir(parents=True, exist_ok=True)
sel = {"TP_k01_01": "47627050", "TP_k03_05": "47627074", "TP_k03_02": "47639008"}
index = []
for label, fid in sel.items():
    zp = next(DATA.glob(f"{fid}_*.zip"))
    with zipfile.ZipFile(zp) as z:
        for tag in ["ET_T23", "AT_T23"]:
            csv = [n for n in z.namelist() if re.search(rf"_{tag}\.csv$", n)][0]
            df = pd.read_csv(io.BytesIO(z.read(csv)), low_memory=False)
            df.columns = [c.strip() for c in df.columns]
            s = pd.to_numeric(df["step_type"], errors="coerce")
            idx = np.flatnonzero(s.to_numpy() == 22)
            if len(idx):
                a, b = max(idx[0] - 5, 0), min(idx[-1] + 5, len(df) - 1)
                df.iloc[a:b + 1].to_csv(OUT / f"{label}_{tag}_step22_window.csv", index=False)
                index.append({"fragment": f"{label}_{tag}_step22_window.csv", "figshare_id": fid, "archive": zp.name, "rows": b - a + 1, "step22_rows": len(idx)})
            codes = sorted(set(s.dropna().astype(int).tolist()))
            hp = [c for c in codes if c >= 511]
            if hp:
                first = {}
                for c in hp:
                    k = np.flatnonzero(s.to_numpy() == c)
                    first[c] = k[0]
                ks = sorted(first.values())[:3]
                rows = pd.concat([df.iloc[max(k - 3, 0):k + 12] for k in ks]).drop_duplicates()
                rows.to_csv(OUT / f"{label}_{tag}_hppc_first_pulses.csv", index=False)
                index.append({"fragment": f"{label}_{tag}_hppc_first_pulses.csv", "figshare_id": fid, "archive": zp.name, "rows": len(rows), "hppc_codes": len(hp)})
pd.DataFrame(index).to_csv(OUT / "INDEX.csv", index=False)
print("fragments v2:", len(index))
