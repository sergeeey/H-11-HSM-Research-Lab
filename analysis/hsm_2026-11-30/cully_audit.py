"""Cully MOESM62 audit (structure and value ranges only; no outcome analysis).
Usage: python cully_audit.py <csv>"""
import sys
import pandas as pd
df = pd.read_csv(sys.argv[1], low_memory=False)
df.columns = [str(c).strip() for c in df.columns]
perf = [c for c in df.columns if "Performance" in c]
dut = [c for c in df.columns if c.startswith("DutyFactor")]
ctl = [c for c in df.columns if c.startswith("CtrlParam")]
print("rows", len(df), "| duty cols", len(dut), "| ctrl cols", len(ctl), "| perf cols", perf)
print("duty ranges:", {c: (df[c].min(), df[c].max()) for c in dut})
print("ctrl min/max over all:", pd.to_numeric(df[ctl].stack(), errors='coerce').agg(['min', 'max']).tolist())
for c in perf:
    s = pd.to_numeric(df[c], errors="coerce")
    print(f"{c}: n={s.notna().sum()}, NaN={s.isna().sum()}, min={s.min():.3f}, median={s.median():.3f}, max={s.max():.3f}")
print("rows with all perf present:", int(pd.to_numeric(df[perf], errors='coerce').notna().all(axis=1).sum()))
