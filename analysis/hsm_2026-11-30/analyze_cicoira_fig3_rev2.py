"""Cicoira/Kim Fig 3a/3b, revision 2 (audit LXIV-04): explicit event windows, leave-series-out baseline,
threshold sensitivity 0.4 / 0.5 / 0.6, window-contamination check. Original analyze_cicoira_fig3.py unchanged.

Usage: python analyze_cicoira_fig3_rev2.py <extracted Dataset folder>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) / "Figure 3"
OUT = Path(__file__).parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
lines = []


def say(m=""):
    print(m)
    lines.append(str(m))


def series_from(path: Path):
    raw = pd.read_csv(path, sep="\t", dtype=float, engine="python")
    cols = list(raw.columns)
    out = {}
    if len(cols) >= 4:
        for k in range(0, len(cols) - 1, 2):
            t = raw.iloc[:, k].to_numpy()
            i = raw.iloc[:, k + 1].to_numpy()
            ok = np.isfinite(t) & np.isfinite(i)
            out[f"{path.stem}_pair{k // 2 + 1}"] = (t[ok], i[ok])
    else:
        t = raw.iloc[:, 0].to_numpy()
        i = raw.iloc[:, 1].to_numpy()
        ok = np.isfinite(t) & np.isfinite(i)
        out[path.stem] = (t[ok], i[ok])
    return out


def events(t, i, thr, base_n=20, win_s=5.0):
    o = np.argsort(t)
    t, i = t[o], i[o]
    base = np.median(i[:base_n])
    below = i < thr * base
    evs, k, n = [], 0, len(i)
    while k < n:
        if below[k]:
            s = k
            while k < n and below[k]:
                k += 1
            if k >= n:  # never recovered inside the record
                evs.append(
                    {
                        "t_event": t[s],
                        "recovered": False,
                        "recovery_ratio": np.nan,
                        "contaminated": True,
                    }
                )
                break
            t_rec = t[k]  # first point back above threshold (explicit recovery time)
            w = (t >= t_rec) & (t <= t_rec + win_s)
            contaminated = bool(np.any(below[w])) or w.sum() < 3
            rec = float(np.median(i[w]) / base) if w.sum() >= 3 else np.nan
            evs.append(
                {
                    "t_event": t[s],
                    "recovered": True,
                    "recovery_ratio": rec,
                    "contaminated": contaminated,
                    "min_ratio": float(np.min(i[s:k]) / base),
                }
            )
        k += 1
    return evs, base


all_series = {}
for f in ["Fig 3a.txt", "Fig 3b.txt"]:
    all_series.update(series_from(ROOT / f))

for thr in [0.4, 0.5, 0.6]:
    rows = []
    for name, (t, i) in all_series.items():
        evs, base = events(t, i, thr)
        for c, e in enumerate(evs, start=1):
            rows.append({"series": name, "cycle": c, "thr": thr, "baseline_A": base, **e})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"cicoira_rev2_events_thr{int(thr * 100)}.csv", index=False)
    say(
        f"== threshold {thr}: events={len(df)}, contaminated windows={int(df['contaminated'].sum()) if len(df) else 0}"
    )
    if df.empty:
        continue
    good = df[df["recovered"] & ~df["contaminated"]].dropna(subset=["recovery_ratio"]).copy()
    say(
        good.groupby("series")["recovery_ratio"]
        .agg(["count", "median", "min"])
        .round(4)
        .to_string()
    )
    for s, g in good.groupby("series"):
        g = g.sort_values("cycle")
        if len(g) >= 3:
            say(
                f"  {s}: slope per cycle {np.polyfit(g['cycle'], g['recovery_ratio'], 1)[0]:+.4f} (n={len(g)})"
            )
    # forecasting: target = cycles 2..n of each series; baselines use ONLY earlier cycles of the same series
    # (persistence) or the mean of OTHER series (leave-series-out); no same-series future information.
    preds, actual, lso = [], [], []
    for s, g in good.groupby("series"):
        g = g.sort_values("cycle")
        r = g["recovery_ratio"].to_numpy()
        others = good[good["series"] != s]["recovery_ratio"].to_numpy()
        for k in range(1, len(r)):
            preds.append(r[k - 1])
            lso.append(others.mean() if len(others) else np.nan)
            actual.append(r[k])
    if actual:
        a, p, m = np.array(actual), np.array(preds), np.array(lso)
        ok = np.isfinite(m)
        say(
            f"  forecast targets n={len(a)}: persistence RMSE={np.sqrt(np.mean((a - p) ** 2)):.4f}, "
            f"leave-series-out mean RMSE={np.sqrt(np.mean((a[ok] - m[ok]) ** 2)):.4f}"
        )
    say("")

say(
    "Scope: electrical recovery only. Mechanical repeated-damage data are absent; joint claim (C3) not tested."
)
say("Caveat: 4 cycles per series; slopes are descriptive, not a monotonic-decline proof.")
(OUT / "cicoira_rev2_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
