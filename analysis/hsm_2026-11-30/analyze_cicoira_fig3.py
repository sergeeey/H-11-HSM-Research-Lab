"""Cicoira/Kim Fig 3a and 3b: electrical recovery across repeated damage events.

Protocol: PROTOCOL_cicoira.md (written before this run). Usage:
    python analyze_cicoira_fig3.py <extracted Dataset folder>
Writes out/cicoira_events.csv and out/cicoira_results.txt
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) / "Figure 3"
OUT = Path(__file__).parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
lines = []


def say(msg=""):
    print(msg)
    lines.append(str(msg))


def load_pairs(path: Path):
    """Fig 3a has 3 (time, current) column pairs; Fig 3b has one pair. Returns dict name->(t, i)."""
    raw = pd.read_csv(path, sep="\t", header=0, dtype=float, engine="python")
    cols = list(raw.columns)
    out = {}
    if len(cols) >= 4:
        for k in range(0, len(cols) - 1, 2):
            t = raw.iloc[:, k].dropna()
            i = raw.iloc[:, k + 1].reindex(t.index)
            out[f"{path.stem}_pair{k // 2 + 1}"] = (t.values, i.values)
    else:
        out[path.stem] = (
            raw.iloc[:, 0].dropna().values,
            raw.iloc[:, 1].reindex(raw.iloc[:, 0].dropna().index).values,
        )
    return out


def events_for(t, i, thr_frac=0.5, base_n=20, post_s=5.0):
    """Protocol metrics: damage event = first sample below thr_frac * baseline (median of first base_n);
    recovery = median current in the window [t_event + 0.5 s, t_event + post_s] relative to baseline."""
    ok = ~np.isnan(i) & ~np.isnan(t)
    t, i = t[ok], i[ok]
    order = np.argsort(t)
    t, i = t[order], i[order]
    base = np.median(i[:base_n])
    below = i < thr_frac * base
    evs = []
    k = 0
    n = len(i)
    while k < n:
        if below[k]:
            # enter event; find end (first return above threshold)
            start = k
            while k < n and below[k]:
                k += 1
            t0 = t[start]
            win = (t >= t0 + 0.5) & (t <= t0 + post_s)
            rec = np.nanmedian(i[win]) / base if win.sum() >= 3 else np.nan
            evs.append(
                {
                    "t_event_s": float(t0),
                    "baseline_A": float(base),
                    "min_ratio": float(np.min(i[start:k]) / base),
                    "recovery_ratio": float(rec),
                    "n_points_in_window": int(win.sum()),
                }
            )
        k += 1
    return evs


series = {}
for f in ["Fig 3a.txt", "Fig 3b.txt"]:
    series.update(load_pairs(ROOT / f))

rows = []
for name, (t, i) in series.items():
    evs = events_for(np.asarray(t, float), np.asarray(i, float))
    for k, e in enumerate(evs, start=1):
        rows.append({"series": name, "cycle": k, **e})
ev = pd.DataFrame(rows)
ev.to_csv(OUT / "cicoira_events.csv", index=False)
say("== Events detected (threshold 50 % of baseline, protocol)")
if ev.empty:
    say("no events detected")
else:
    say(
        ev.groupby("series")
        .agg(
            n_events=("cycle", "count"),
            base_A=("baseline_A", "median"),
            rec_median=("recovery_ratio", "median"),
            rec_min=("recovery_ratio", "min"),
            min_ratio_median=("min_ratio", "median"),
        )
        .round(4)
        .to_string()
    )
    say("")
    for s, g in ev.groupby("series"):
        g = g.dropna(subset=["recovery_ratio"]).sort_values("cycle")
        if len(g) >= 3:
            slope = np.polyfit(g["cycle"], g["recovery_ratio"], 1)[0]
            say(f"{s}: slope of recovery_ratio per cycle = {slope:+.4f} (n cycles={len(g)})")
        else:
            say(f"{s}: too few cycles for slope (n={len(g)})")
    # persistence vs mean baseline on recovery ratio (predict next cycle)
    pers, mean_b, act = [], [], []
    for s, g in ev.groupby("series"):
        g = g.dropna(subset=["recovery_ratio"]).sort_values("cycle")
        r = g["recovery_ratio"].values
        for k in range(1, len(r)):
            pers.append(r[k - 1])
            act.append(r[k])
    if act:
        pers = np.array(pers)
        act = np.array(act)
        say(f"One-step persistence RMSE = {np.sqrt(np.mean((act - pers) ** 2)):.4f} (n={len(act)})")
        all_r = ev["recovery_ratio"].dropna().values
        say(
            f"Mean-baseline RMSE (pooled mean of all cycles, in-sample) = {np.sqrt(np.mean((act - all_r.mean()) ** 2)):.4f}"
        )
say("")
say(
    "Mechanical repeated-damage data: NOT PRESENT in this archive (Fig 2 and Fig 6 are single-series)."
)
say("Joint mechanical+electrical claim (C3): NOT TESTED.")
(OUT / "cicoira_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
