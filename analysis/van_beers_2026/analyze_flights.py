"""Stage 2: per-flight energy and tracking features, then the pre-registered tests in PROTOCOL.md.

Usage: python analyze_flights.py <extracted_root>
Writes out/flights_dragonfly.csv, out/flights_hoverfly.csv, out/results.txt.
Outcome computation follows PROTOCOL.md (created before this run).
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(sys.argv[1])
HERE = Path(__file__).parent
OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)
log_lines = []


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg)
    log_lines.append(msg)


def dmg_fraction(s: str):
    if s.startswith("No damage"):
        return 0.0
    m = re.match(r"(\d+)% damage", s)
    return float(m.group(1)) if m else np.nan


def task_family(s: str):
    s_l = s.lower()
    if "chatter" in s_l:
        fam = "chatter"
    elif "circle" in s_l or "cir" in s_l:
        fam = "circle"
    elif "sp" in s_l:
        fam = "SP"
    elif "hover" in s_l:
        fam = "hover"
    else:
        fam = "other"
    return fam


def wind_flag(s: str):
    return "+F" in s


def load_flights(
    drone: str,
    folder: str,
    prefix: str,
    active_thr: float,
    vcol: str,
    icol: str,
    mcols: list[str],
    t_col: str,
    t_scale: float,
    has_pos: bool,
):
    base = ROOT / folder
    fl = pd.read_csv(base / f"{prefix}_file_log.csv")
    fl.columns = [c.strip() for c in fl.columns]
    fid = json.loads((base / "FIDINFO.json").read_text(encoding="utf-8"))
    rows = []
    for _, r in fl.iterrows():
        onboard = str(r["Onboard Name"]).strip()
        fid_key = f"FID{int(r['Flight ID']):04d}"
        dmg = fid[fid_key]["dmg"]
        loc = fid[fid_key]["location"]
        matches = list(base.rglob(onboard + ".csv"))
        if len(matches) != 1:
            rows.append(
                {"drone": drone, "flight_id": r["Flight ID"], "error": f"{len(matches)} files"}
            )
            continue
        p = matches[0]
        df = pd.read_csv(p, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        t = pd.to_numeric(df[t_col], errors="coerce") * t_scale
        v = pd.to_numeric(df[vcol], errors="coerce")
        i = pd.to_numeric(df[icol], errors="coerce")
        if drone == "dragonfly":
            v = v / 100.0  # 0.01 V units, see PROTOCOL.md
            i = i / 100.0  # 0.01 A units
        power = v * i  # W (dragonfly) or W (hoverfly, V*A)
        motors = df[mcols].apply(pd.to_numeric, errors="coerce")
        mmean = motors.mean(axis=1)
        active = mmean > active_thr
        if active.sum() < 10:
            rows.append({"drone": drone, "flight_id": r["Flight ID"], "error": "no active window"})
            continue
        idx = np.where(active.values)[0]
        a0, a1 = idx[0], idx[-1]
        win = slice(a0, a1 + 1)
        tw = t.values[win]
        pw = power.values[win]
        valid = ~np.isnan(pw) & ~np.isnan(tw)
        tw, pw = tw[valid], pw[valid]
        if len(tw) < 10:
            rows.append({"drone": drone, "flight_id": r["Flight ID"], "error": "few valid samples"})
            continue
        duration = float(tw[-1] - tw[0])
        energy = float(np.trapezoid(pw, tw))
        rec = {
            "drone": drone,
            "flight_id": int(r["Flight ID"]),
            "log": onboard,
            "session": p.parent.name,
            "fid": fid_key,
            "dmg_text": dmg,
            "dmg_frac": dmg_fraction(dmg),
            # WHY: HoverFly labels carry only damage %, and PROTOCOL.md names all its flights hover tasks.
            "family": "hover" if drone == "hoverfly" else task_family(dmg),
            "wind": wind_flag(dmg),
            "location": loc,
            "active_duration_s": duration,
            "P_mean_W": float(np.mean(pw)),
            "P_sd_W": float(np.std(pw)),
            "E_active_J": energy,
            "E_per_s_W": energy / duration if duration > 0 else np.nan,
            "V_mean_V": float(np.nanmean(v.values[win])),
            "I_mean_A": float(np.nanmean(i.values[win])),
            "n_active_rows": int(len(tw)),
        }
        if has_pos:
            ps = df[["pos[0]", "pos[1]", "posSp[0]", "posSp[1]"]].apply(
                pd.to_numeric, errors="coerce"
            )
            e = np.sqrt((ps["pos[0]"] - ps["posSp[0]"]) ** 2 + (ps["pos[1]"] - ps["posSp[1]"]) ** 2)
            ew = e.values[win][valid]
            rec["track_rms_m"] = float(np.sqrt(np.nanmean(ew**2)))
        rows.append(rec)
    out = pd.DataFrame(rows)
    return out


# --- DragonFly (raw V, A in 0.01 units; motors 0..1) ---
dfy = load_flights(
    "dragonfly",
    "flight_dragonfly_exp",
    "DragonFly",
    active_thr=0.15,
    vcol="vbatLatest",
    icol="amperageLatest",
    mcols=["motor[0]", "motor[1]", "motor[2]", "motor[3]"],
    t_col="timeUs",
    t_scale=1e-6,
    has_pos=True,
)
dfy.to_csv(OUT / "flights_dragonfly.csv", index=False)
say(
    "DragonFly flights extracted:",
    len(dfy),
    "errors:",
    int(dfy.get("error", pd.Series()).notna().sum()),
)

# --- HoverFly (V, A as recorded; motors 158..2047) ---
hvf = load_flights(
    "hoverfly",
    "flight_hoverfly_exp",
    "HoverFly",
    active_thr=300,
    vcol="vbatLatest (V)",
    icol="amperageLatest (A)",
    mcols=["motor[0]", "motor[1]", "motor[2]", "motor[3]"],
    t_col="time (s)",
    t_scale=1.0,
    has_pos=False,
)
hvf.to_csv(OUT / "flights_hoverfly.csv", index=False)
say(
    "HoverFly flights extracted:",
    len(hvf),
    "errors:",
    int(hvf.get("error", pd.Series()).notna().sum()),
)


# ----------------------------------------------------------------------------
# H1 (Q1): within family and session, log(P_mean / ref) vs damage fraction; cluster by session.
# ----------------------------------------------------------------------------
def h1(df: pd.DataFrame, label: str):
    d = df[df.get("error").isna()].copy() if "error" in df else df.copy()
    d = d[d["dmg_frac"].notna() & (d["family"] != "other")]
    ref_sess = (
        d[d["dmg_frac"] == 0].groupby(["session", "family"])["P_mean_W"].median().rename("ref_sess")
    )
    ref_fam = d[d["dmg_frac"] == 0].groupby("family")["P_mean_W"].median().rename("ref_fam")
    d = d.join(ref_sess, on=["session", "family"]).join(ref_fam, on="family")
    d["ref"] = d["ref_sess"].fillna(d["ref_fam"])
    d["ref_source"] = np.where(d["ref_sess"].notna(), "session", "family")
    d["log_ratio"] = np.log(d["P_mean_W"] / d["ref"])
    d["dose"] = d["dmg_frac"] / 10.0
    say(
        f"\n== H1 {label}: n={len(d)}, sessions={d['session'].nunique()}, families={sorted(d['family'].unique())}"
    )
    say("reference source counts:", d["ref_source"].value_counts().to_dict())
    say("undamaged flights (reference set):", int((d["dmg_frac"] == 0).sum()))
    res = {}
    for fam, g in d.groupby("family"):
        if g["dmg_frac"].nunique() < 2 or len(g) < 6:
            say(
                f"  {fam}: insufficient variation (n={len(g)}, levels={sorted(g['dmg_frac'].unique())})"
            )
            continue
        X = pd.get_dummies(g[["dose", "location"]], columns=["location"], drop_first=True).astype(
            float
        )
        X = sm.add_constant(X)
        y = g["log_ratio"]
        groups = g["session"].astype("category").cat.codes
        if groups.nunique() < 3:
            say(
                f"  {fam}: fewer than 3 session clusters ({groups.nunique()}), CI unreliable; reporting naive OLS"
            )
            m = sm.OLS(y, X).fit()
        else:
            m = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
        b, lo, hi = m.params["dose"], *m.conf_int().loc["dose"]
        rel = np.exp(b * 1.0) - 1  # relative change in power per +10 percentage points of damage
        say(
            f"  {fam}: dose coef={b:+.4f} (95% CI {lo:+.4f}..{hi:+.4f}), "
            f"per +10 pp damage: {100 * rel:+.1f}% power, n={len(g)}, clusters={groups.nunique()}"
        )
        res[fam] = {"coef": b, "lo": lo, "hi": hi, "n": len(g)}
    return d, res


dfy_h1, res_df = h1(dfy, "DragonFly (autonomous)")
hvf_h1, res_hv = h1(hvf, "HoverFly (manual, negative control)")
dfy_h1.to_csv(OUT / "h1_dragonfly_rows.csv", index=False)
hvf_h1.to_csv(OUT / "h1_hoverfly_rows.csv", index=False)

# Session-level aggregate check: median log ratio per session and family, then dose slope on sessions.
say("\n== H1 session-aggregate check (DragonFly)")
agg = dfy_h1.groupby(["session", "family", "dmg_frac"])["log_ratio"].median().reset_index()
for fam, g in agg.groupby("family"):
    if g["dmg_frac"].nunique() < 2 or len(g) < 4:
        continue
    slope = np.polyfit(g["dmg_frac"] / 10.0, g["log_ratio"], 1)[0]
    say(f"  {fam}: slope of session-median log ratio per +10 pp = {slope:+.4f} (rows={len(g)})")

# ----------------------------------------------------------------------------
# H2 (Q2): LOSO prediction of track_rms (DragonFly only). Base models exclude energy.
# ----------------------------------------------------------------------------
say("\n== H2 leave-one-session-out prediction of track_rms (DragonFly)")
h2 = (
    dfy[dfy.get("error").isna() & dfy["track_rms_m"].notna()].copy()
    if "error" in dfy
    else dfy.copy()
)
h2 = h2.sort_values(["drone", "flight_id"]).reset_index(drop=True)
h2["prev_track"] = h2["track_rms_m"].shift(1)
h2_prev_session = h2["session"].shift(1)
h2 = h2[(h2["session"] == h2_prev_session) & h2["prev_track"].notna()].copy()
h2["dose"] = h2["dmg_frac"] / 10.0
h2 = h2[h2["family"] != "other"]
fam_d = pd.get_dummies(h2["family"], drop_first=True).astype(float)
loc_d = pd.get_dummies(h2["location"], drop_first=True).astype(float)
base_X = pd.concat([fam_d, loc_d, h2[["dose", "prev_track"]]], axis=1)
energy_X = pd.concat([base_X, h2[["P_mean_W", "E_per_s_W"]].astype(float)], axis=1)


def loso(X: pd.DataFrame, y: pd.Series, groups: pd.Series, name: str):
    preds = pd.Series(index=y.index, dtype=float)
    for s in groups.unique():
        tr, te = groups != s, groups == s
        Xtr = sm.add_constant(X[tr], has_constant="add")
        Xte = sm.add_constant(X[te], has_constant="add")
        m = sm.OLS(y[tr], Xtr).fit()
        preds[te] = m.predict(Xte)
    rmse = float(np.sqrt(np.mean((y - preds) ** 2)))
    say(f"  {name}: LOSO RMSE = {rmse:.5f} m (n={len(y)}, sessions={groups.nunique()})")
    return rmse, preds


y2 = h2["track_rms_m"]
g2 = h2["session"]
persist = np.sqrt(np.mean((y2 - h2["prev_track"]) ** 2))
say(f"  persistence (previous flight, same session): RMSE = {persist:.5f} m")
r_base, _ = loso(base_X, y2, g2, "base (family+location+dose+prev_track)")
r_en, _ = loso(energy_X, y2, g2, "base + energy (P_mean, E_per_s)")
say(
    f"  relative change energy vs base: {100 * (r_en / r_base - 1):+.1f}% RMSE (protocol threshold: <= -5%)"
)
h2.to_csv(OUT / "h2_dragonfly_rows.csv", index=False)

(OUT / "results.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
say("\nwritten: out/results.txt")
