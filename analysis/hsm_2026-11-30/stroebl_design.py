"""Stroebl design identifiability check (metadata only). Protocol: PROTOCOL_stroebl.md.

Usage: python stroebl_design.py <experiments_meta.csv>
Writes out/stroebl_design_table.csv and out/stroebl_design.txt
"""

import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
meta = pd.read_csv(sys.argv[1])
lines = []


def say(m=""):
    print(m)
    lines.append(str(m))


k = meta[meta["type"] == "k"].copy()
say(f"calendar cells (type k): {len(k)} of {len(meta)}")
tab = (
    k.groupby(["amb_temp_tp", "sampling", "stage"])
    .agg(
        cells=("serial", "count"),
        tp_values=("tp", lambda s: sorted(set(s))),
        soc_values=("soc_max_tp", lambda s: sorted(set(s))),
    )
    .reset_index()
)
say(tab.to_string(index=False))
tab.to_csv(OUT / "stroebl_design_table.csv", index=False)
say("")

# Identifiability: within each temperature, do two or more sampling regimes share an SOC level?
ident = []
for T, g in k.groupby("amb_temp_tp"):
    regimes = g.groupby("sampling")["soc_max_tp"].apply(lambda s: set(s))
    shared = set()
    names = list(regimes.index)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            shared |= regimes[names[a]] & regimes[names[b]]
    ident.append(
        {
            "temp_C": T,
            "regimes": names,
            "shared_soc_levels": sorted(shared),
            "identifiable": len(shared) > 0,
        }
    )
ident = pd.DataFrame(ident)
say("Identifiability of sampling regime within temperature (shared SOC levels):")
say(ident.to_string(index=False))
say("")
# Stage confound: stage 1 vs 2 vs sampling
say("Stage vs sampling (cells):")
say(pd.crosstab(k["sampling"], k["stage"]).to_string())
say("")
n_ident = int(ident["identifiable"].sum())
say(f"Temperatures with an identifiable regime comparison: {n_ident} of {len(ident)}")
say(
    "Conclusion: "
    + (
        "some comparison possible; still needs outcome data"
        if n_ident
        else "no temperature offers a matched comparison of sampling regimes; causal effect of diagnostics NOT identifiable from this design"
    )
)
(OUT / "stroebl_design.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
