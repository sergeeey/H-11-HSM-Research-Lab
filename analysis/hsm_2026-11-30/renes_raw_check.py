"""Check text placeholders in Renes numeric columns (audit; no outcome analysis)."""
import sys
import pandas as pd
path = sys.argv[1]
for sh in ["Experiment_1", "Experiment_2"]:
    raw = pd.read_excel(path, sheet_name=sh, dtype=object)
    raw.columns = [str(c).strip() for c in raw.columns]
    for c in raw.columns[3:]:
        bad = raw[c][pd.to_numeric(raw[c], errors="coerce").isna() & raw[c].notna()]
        if len(bad):
            print(sh, "|", c, "| non-numeric values:", bad.astype(str).value_counts().to_dict())
    e2 = raw if sh == "Experiment_2" else None
print("done")
