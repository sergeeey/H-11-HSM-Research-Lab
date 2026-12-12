"""Stage 0 for handoff sources: structure inspection only (no outcome computation).

Usage: python inspect_sources.py <data_root>
"""

import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1])

# Renes (SND 2024-297): functional_dataset.xlsx
xl = pd.ExcelFile(ROOT / "renes" / "functional_dataset.xlsx")
print("RENES sheets:", xl.sheet_names)
for sh in xl.sheet_names:
    df = xl.parse(sh, header=None)
    print(f"-- {sh}: shape {df.shape}")
    print(df.head(12).to_string(max_colwidth=28))
    print()

# Cully: Ext Data Fig7 source CSV
cdf = pd.read_csv(ROOT / "cully" / "41586_2015_BFnature14422_MOESM62_ESM.csv", low_memory=False)
print("CULLY shape:", cdf.shape)
print(list(cdf.columns)[:30])
print(cdf.head(5).to_string(max_colwidth=24))
print()

# Cicoira/Kim zenodo zip: list contents only
with zipfile.ZipFile(ROOT / "cicoira" / "Dataset_Cicoira_Materials_Horizons_2026.zip") as z:
    infos = z.infolist()
    print("CICOIRA zip entries:", len(infos))
    for i in infos[:60]:
        print(f"  {i.file_size:>10}  {i.filename}")
print()

# Stroebl figshare meta
sm = pd.read_csv(ROOT / "stroebl" / "experiments_meta.csv")
print("STROEBL meta shape:", sm.shape)
print(list(sm.columns))
print(sm.head(8).to_string(max_colwidth=24))
