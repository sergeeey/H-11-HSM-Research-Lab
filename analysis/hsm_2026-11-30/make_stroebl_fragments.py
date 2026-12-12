"""Compact primary fragments for independent verification (small, no full archives).

For 3 representative archives (1 with RPT, 1 without, 1 with an unmapped-free stage-2 case) it writes:
  - the meta.txt header lines of ET_T23 and AT_T23 (dates, serial, position);
  - the step-6 segment rows (run_time, c_vol, c_cur) of ET_T23 and AT_T23, capped at 2 000 rows each;
  - the segment list (kind, duration, Ah, mean current) for the whole ET_T23 and AT_T23 files.
Writes into out/fragments/. Usage: python make_stroebl_fragments.py <stroebl data folder>
"""

import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(sys.argv[1]) / "kid"
OUT = Path(__file__).parent / "out" / "fragments"
OUT.mkdir(parents=True, exist_ok=True)
sel = {"rpt_cell_TP_k01_01": "47627050", "no_rpt_cell_TP_k03_05": "47627074", "rpt_cell_TP_k03_02": "47639008"}
for label, fid in sel.items():
    zp = next(DATA.glob(f"{fid}_*.zip"))
    with zipfile.ZipFile(zp) as z:
        for tag in ["ET_T23", "AT_T23"]:
            mt = [n for n in z.namelist() if re.search(rf"_{tag}_meta\.txt$", n)][0]
            head = z.read(mt).decode("utf-8", "ignore").splitlines()[:6]
            (OUT / f"{label}_{tag}_meta_head.txt").write_text(
                "\n".join(head) + "\n", encoding="utf-8"
            )
            csv = [n for n in z.namelist() if re.search(rf"_{tag}\.csv$", n)][0]
            df = pd.read_csv(
                io.BytesIO(z.read(csv)), usecols=["run_time", "c_vol", "c_cur"], low_memory=False
            )
            df.head(2000).to_csv(OUT / f"{label}_{tag}_first2000rows.csv", index=False)
            # segments
            i = pd.to_numeric(df["c_cur"], errors="coerce").to_numpy()
            sgn = np.sign(i)
            segs, k, n = [], 0, len(i)
            p = df["run_time"].astype(str).str.split(":", expand=True)
            t = (
                pd.to_numeric(p[0]) * 3600 + pd.to_numeric(p[1]) * 60 + pd.to_numeric(p[2])
            ).to_numpy()
            while k < n:
                if sgn[k] == 0 or not np.isfinite(sgn[k]):
                    k += 1
                    continue
                s = k
                while k < n and sgn[k] == sgn[s]:
                    k += 1
                if k - s >= 3:
                    segs.append(
                        {
                            "kind": "discharge" if sgn[s] < 0 else "charge",
                            "row_start": s,
                            "row_end": k - 1,
                            "dur_h": round((t[k - 1] - t[s]) / 3600, 4),
                            "Ah": round(float(np.trapezoid(np.abs(i[s:k]), t[s:k]) / 3600), 4),
                            "mean_A": round(float(np.mean(np.abs(i[s:k]))), 4),
                        }
                    )
            pd.DataFrame(segs).to_csv(OUT / f"{label}_{tag}_segments.csv", index=False)
print("fragments written to", OUT)
