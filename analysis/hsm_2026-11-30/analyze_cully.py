"""Cully MOESM62: repertoire of behaviours above an expected-performance threshold across adaptation steps.

Protocol: PROTOCOL_cully.md (written before this run). Usage: python analyze_cully.py <csv>
Writes out/cully_repertoire.csv and out/cully_results.txt
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
lines = []


def say(m=""):
    print(m)
    lines.append(str(m))


df = pd.read_csv(sys.argv[1], low_memory=False)
df.columns = [str(c).strip() for c in df.columns]
steps = ["INIT", "T1", "T2", "T3", "T4", "T5", "T6", "Final"]
cols = {s: f"{s}_ExpectedPerformance(m/5s)" for s in steps}
P = pd.DataFrame({s: pd.to_numeric(df[cols[s]], errors="coerce") for s in steps})
say(f"behaviours: {len(P)}; complete rows: {int(P.notna().all(axis=1).sum())}")

rows = []
for thr in [0.25, 0.5, 1.0]:
    avail = P >= thr
    rep = avail.mean()
    for s in steps:
        rows.append(
            {
                "threshold_m5s": thr,
                "step": s,
                "repertoire_frac": round(float(rep[s]), 4),
                "repertoire_count": int(avail[s].sum()),
            }
        )
rep_df = pd.DataFrame(rows)
rep_df.to_csv(OUT / "cully_repertoire.csv", index=False)
say("== Repertoire (fraction of behaviours with expected performance >= threshold)")
say(
    rep_df.pivot(index="step", columns="threshold_m5s", values="repertoire_frac")
    .reindex(steps)
    .to_string()
)
say("")

thr = 0.5
avail = P >= thr
survive = (avail["INIT"] & avail["Final"]).sum() / max(avail["INIT"].sum(), 1)
acquired = (~avail["INIT"] & avail["Final"]).sum()
lost = (avail["INIT"] & ~avail["Final"]).sum()
say(
    f"threshold {thr}: survival (INIT->Final) = {survive:.3f}; acquired = {acquired}; lost = {lost}"
)
say(
    f"threshold {thr}: intermediate dips (available at some T, not in INIT or Final) = "
    f"{int((avail.drop(columns=['INIT', 'Final']).any(axis=1) & ~avail['INIT'] & ~avail['Final']).sum())}"
)
say("")

# F2: best INIT behaviour in Final
best = P["INIT"].idxmax()
pct = P["Final"].rank(pct=True, ascending=False)[best]
say(
    f"F2: best INIT behaviour (row {best}, INIT={P.loc[best, 'INIT']:.3f}) -> Final={P.loc[best, 'Final']:.3f}, "
    f"rank percentile (top = {pct * 100:.2f} %)"
)
say(f"F2 rule (top 1 %): {'confirmed' if pct <= 0.01 else 'not confirmed for this map'}")
say("")

# Persistence check on repertoire counts
cnt = rep_df[rep_df.threshold_m5s == thr].set_index("step")["repertoire_count"].reindex(steps)
say("F1 monotone non-increase at all thresholds?")
for t in [0.25, 0.5, 1.0]:
    c = (
        rep_df[rep_df.threshold_m5s == t]
        .set_index("step")["repertoire_count"]
        .reindex(steps)
        .values
    )
    say(
        f"  thr {t}: INIT->Final {c[0]} -> {c[-1]}; monotone non-increase across steps: {bool(np.all(np.diff(c) <= 0))}"
    )
say("")
say(
    "Caveat: ExpectedPerformance is model-predicted, not measured; no undamaged control map in this file."
)
(OUT / "cully_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
