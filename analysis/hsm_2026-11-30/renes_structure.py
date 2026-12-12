"""Renes (SND 2024-297) structure audit: days, treatments, replicates, pairing keys, missingness.
Read-only. Usage: python renes_structure.py <path to functional_dataset.xlsx>
"""

import sys

import pandas as pd

path = sys.argv[1]
xl = pd.ExcelFile(path)
for sh in xl.sheet_names:
    df = xl.parse(sh)
    df.columns = [str(c).strip() for c in df.columns]
    print(f"== {sh}: shape {df.shape}")
    print("columns:", list(df.columns))
    for c in df.columns[:3]:
        print(f"{c}: {df[c].value_counts(dropna=False).sort_index().to_dict()}")
    rep_cols = [c for c in df.columns if "replicate" in c.lower()]
    print("missing per column:", df.isna().sum().to_dict())
    keys = [
        c
        for c in df.columns
        if c.lower() in ("day", "temperature treatment", "ph treatment") or "replicate" in c.lower()
    ]
    if keys:
        g = df.groupby(keys).size()
        print("rows per (keys) combination: min", g.min(), "max", g.max(), "n combos", len(g))
    print()
