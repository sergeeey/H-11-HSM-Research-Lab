"""Van Beers independent recheck (priority 5).

(a) Independent recomputation of per-flight P_mean and E_active directly from raw LOG files,
    written separately from analysis/van_beers_2026/analyze_flights.py (different code path).
(b) Agreement with the earlier table (out of analysis/van_beers_2026/out/flights_*.csv).
(c) Sensitivity of the H1 family-level effect to the active-window threshold (0.10 / 0.15 / 0.25).

Usage: python vb_recheck.py <extracted_root> <van_beers analysis folder>
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(sys.argv[1])
PREV = Path(sys.argv[2]) / "out"
OUT = Path(__file__).parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
lines = []


def say(m=""):
    print(m)
    lines.append(str(m))


def read_log(p: Path):
    df = pd.read_csv(p, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    return df


def per_flight(df, drone, thr):
    if drone == "dragonfly":
        t = pd.to_numeric(df["timeUs"], errors="coerce").to_numpy() * 1e-6
        v = pd.to_numeric(df["vbatLatest"], errors="coerce").to_numpy() / 100.0
        i = pd.to_numeric(df["amperageLatest"], errors="coerce").to_numpy() / 100.0
        mot = (
            df[["motor[0]", "motor[1]", "motor[2]", "motor[3]"]]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy()
            .mean(axis=1)
        )
    else:
        t = pd.to_numeric(df["time (s)"], errors="coerce").to_numpy()
        v = pd.to_numeric(df["vbatLatest (V)"], errors="coerce").to_numpy()
        i = pd.to_numeric(df["amperageLatest (A)"], errors="coerce").to_numpy()
        mot = (
            df[["motor[0]", "motor[1]", "motor[2]", "motor[3]"]]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy()
            .mean(axis=1)
        )
    act = np.where(mot > thr)[0]
    if len(act) < 10:
        return np.nan, np.nan
    a0, a1 = act[0], act[-1] + 1
    t, p = t[a0:a1], (v * i)[a0:a1]
    ok = np.isfinite(t) & np.isfinite(p)
    t, p = t[ok], p[ok]
    if len(t) < 2:
        return np.nan, np.nan
    e = float(np.sum(0.5 * (p[1:] + p[:-1]) * np.diff(t)))  # trapezoid written out by hand
    return float(np.mean(p)), e


def run(drone, folder, prefix, thr, vcol_dummy=None):
    fl = pd.read_csv(ROOT / folder / f"{prefix}_file_log.csv")
    fl.columns = [c.strip() for c in fl.columns]
    logs = {p.name: p for p in (ROOT / folder).rglob("LOG*.csv")}
    out = []
    for _, r in fl.iterrows():
        name = str(r["Onboard Name"]).strip() + ".csv"
        if name not in logs:
            continue
        df = read_log(logs[name])
        pm, e = per_flight(df, drone, thr)
        out.append(
            {"drone": drone, "flight_id": int(r["Flight ID"]), "P_mean_recheck": pm, "E_recheck": e}
        )
    return pd.DataFrame(out)


for drone, folder, prefix, prev_name in [
    ("dragonfly", "flight_dragonfly_exp", "DragonFly", "flights_dragonfly.csv"),
    ("hoverfly", "flight_hoverfly_exp", "HoverFly", "flights_hoverfly.csv"),
]:
    thr = 0.15 if drone == "dragonfly" else 300
    re = run(drone, folder, prefix, thr)
    prev = pd.read_csv(PREV / prev_name)
    m = prev.merge(re, on=["drone", "flight_id"], how="inner")
    rel_p = np.abs(m["P_mean_W"] - m["P_mean_recheck"]) / np.abs(m["P_mean_W"])
    rel_e = np.abs(m["E_active_J"] - m["E_recheck"]) / np.abs(m["E_active_J"])
    say(
        f"{drone}: n={len(m)}; max relative diff P_mean = {rel_p.max():.2e}, E_active = {rel_e.max():.2e}"
    )
    say(
        f"{drone}: P_mean agreement (rel < 1e-9): {int((rel_p < 1e-9).sum())}/{len(m)}; "
        f"E agreement (rel < 1e-9): {int((rel_e < 1e-9).sum())}/{len(m)}"
    )
    re.to_csv(OUT / f"recheck_{drone}.csv", index=False)

# (c) threshold sensitivity for family-normalised dose effect (DragonFly), from the recheck energies
dy = pd.read_csv(PREV / "h1_dragonfly_rows.csv")[
    ["flight_id", "session", "family", "dmg_frac", "dose", "location"]
]
for thr in [0.10, 0.15, 0.25]:
    re = run("dragonfly", "flight_dragonfly_exp", "DragonFly", thr)
    d = dy.merge(re[["flight_id", "P_mean_recheck"]], on="flight_id", how="left").dropna(
        subset=["P_mean_recheck"]
    )
    ref = (
        d[d["dmg_frac"] == 0]
        .groupby(["session", "family"])["P_mean_recheck"]
        .median()
        .rename("ref")
    )
    famref = d[d["dmg_frac"] == 0].groupby("family")["P_mean_recheck"].median().rename("famref")
    d = d.join(ref, on=["session", "family"]).join(famref, on="family")
    d["ref"] = d["ref"].fillna(d["famref"])
    d["lr"] = np.log(d["P_mean_recheck"] / d["ref"])
    for fam in ["circle", "SP", "hover"]:
        g = d[(d["family"] == fam) & d["lr"].notna()]
        if g["dose"].nunique() < 2:
            continue
        X = sm.add_constant(g[["dose"]].astype(float))
        groups = g["session"].astype("category").cat.codes
        m = sm.OLS(g["lr"], X).fit(cov_type="cluster", cov_kwds={"groups": groups})
        ci = m.conf_int().loc["dose"]
        say(
            f"threshold {thr} | {fam}: dose coef {m.params['dose']:+.4f} (95% CI {ci[0]:+.4f}..{ci[1]:+.4f}), n={len(g)}"
        )
say(
    "Note: HoverFly is not pooled with DragonFly: different drone, battery and controller; no common model is justified."
)
(OUT / "vb_recheck.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
