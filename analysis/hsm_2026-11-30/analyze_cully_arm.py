"""Cully et al. 2015 robotic-arm data (MOESM63): ITE vs BO after damage. Protocol: PROTOCOL_cully_arm.md.

Usage: python analyze_cully_arm.py <path to MOESM63.csv>
Writes out/cully_arm_conditions.csv and out/cully_arm_results.txt
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

SRC = sys.argv[1]
OUT = Path(__file__).parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
lines = []


def say(m=""):
    print(m)
    lines.append(str(m))


raw = pd.read_csv(SRC, sep=",", header=None, dtype=str, lineterminator="\r", low_memory=False)
raw = raw.fillna("")


# Block layout (verified by inspection): ITE time cols 70-83 (0-based 69-82), BO time 85-98 (84-97),
# ITE perf 101-114 (100-113), BO perf 116-129 (115-128); success rate ITE col 66 (65), BO col 67 (66);
# rows 2..16 (0-based) = 15 repetitions; success-rate rows 2..15 = 14 conditions.
def block(c0, n_rep=15):
    return raw.iloc[2 : 2 + n_rep, c0 : c0 + 14].apply(pd.to_numeric, errors="coerce").to_numpy()


ite_t, bo_t = block(69), block(84)
ite_p, bo_p = block(100), block(115)
sr_ite = pd.to_numeric(raw.iloc[2:16, 65], errors="coerce").to_numpy()
sr_bo = pd.to_numeric(raw.iloc[2:16, 66], errors="coerce").to_numpy()
say(f"shapes: ITE time {ite_t.shape}, BO time {bo_t.shape}, perf {ite_p.shape}, {bo_p.shape}")
say(f"non-finite cells: ITE time {int(np.isnan(ite_t).sum())}, BO time {int(np.isnan(bo_t).sum())}")

rows = []
for c in range(14):
    t_i, t_b = ite_t[:, c], bo_t[:, c]
    p_i, p_b = ite_p[:, c], bo_p[:, c]
    s_i_calc = float(np.mean(t_i <= 30))
    s_b_calc = float(np.mean(t_b <= 30))
    thr_i = float(np.mean(p_i >= -0.05))
    thr_b = float(np.mean(p_b >= -0.05))
    rows.append(
        {
            "condition": c + 1,
            "ITE_success_calc": s_i_calc,
            "BO_success_calc": s_b_calc,
            "ITE_success_header": sr_ite[c],
            "BO_success_header": sr_bo[c],
            "ITE_perf_mean": float(np.nanmean(p_i)),
            "BO_perf_mean": float(np.nanmean(p_b)),
            "ITE_perf_ge_thr": thr_i,
            "BO_perf_ge_thr": thr_b,
            "ITE_median_trials_success": float(np.median(t_i[t_i <= 30]))
            if (t_i <= 30).any()
            else np.nan,
            "BO_median_trials_success": float(np.median(t_b[t_b <= 30]))
            if (t_b <= 30).any()
            else np.nan,
        }
    )
cond = pd.DataFrame(rows)
cond.to_csv(OUT / "cully_arm_conditions.csv", index=False)

# Consistency checks
mism_s = int(
    np.sum(~np.isclose(cond["ITE_success_calc"], cond["ITE_success_header"], atol=1e-3))
    + np.sum(~np.isclose(cond["BO_success_calc"], cond["BO_success_header"], atol=1e-3))
)
say(f"header vs recomputed success-rate mismatches (ITE+BO, 28 checks): {mism_s}")
sr_match = np.mean(np.isclose(ite_t <= 30, ite_p >= -0.05).astype(float))
sr_match_bo = np.mean(np.isclose(bo_t <= 30, bo_p >= -0.05).astype(float))
say(f"agreement success(time<=30) vs perf>=-0.05 m: ITE {sr_match:.3f}, BO {sr_match_bo:.3f}")
say("")
say(cond.round(3).to_string(index=False))
say("")

# A1: success-rate comparison per condition
diff = cond["ITE_success_calc"] - cond["BO_success_calc"]
n_ite_ge = int((diff >= 0).sum())
n_ite_gt = int((diff > 0).sum())
n_bo_gt = int((diff < 0).sum())
nonzero = diff[diff != 0]
p_sign = binomtest(int((nonzero > 0).sum()), len(nonzero), 0.5).pvalue if len(nonzero) else 1.0
say(
    f"A1 success: ITE >= BO in {n_ite_ge}/14 conditions (strictly greater {n_ite_gt}, BO greater {n_bo_gt}); "
    f"mean difference {diff.mean():+.3f}; sign test p = {p_sign:.3f}"
)
say(
    f"A1 rule (>= 8 of 14 with ITE >= BO, mean diff >= 0.10, sign p <= 0.05): "
    f"{'met' if (n_ite_ge >= 8 and diff.mean() >= 0.10 and p_sign <= 0.05) else 'not met'}"
)
# A2: final performance
dp = cond["ITE_perf_mean"] - cond["BO_perf_mean"]
try:
    p_w = wilcoxon(dp).pvalue
except ValueError:
    p_w = np.nan
say(
    f"A2 perf: ITE - BO per condition median {dp.median():+.4f} m, ITE better in {int((dp > 0).sum())}/14, Wilcoxon p = {p_w:.3f}"
)
say(
    f"A2 rule (median diff >= 0.005 m and sign p <= 0.05): "
    f"{'met' if (dp.median() >= 0.005 and binomtest(int((dp > 0).sum()), 14, 0.5).pvalue <= 0.05) else 'not met'}"
)
say("")
# A3: conditions with zero success for both algorithms
zero_both = cond[(cond["ITE_success_calc"] == 0) & (cond["BO_success_calc"] == 0)][
    "condition"
].tolist()
say(
    f"A3 counterexamples (no success for either algorithm within 30 trials): conditions {zero_both if zero_both else 'none'}"
)
(OUT / "cully_arm_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
