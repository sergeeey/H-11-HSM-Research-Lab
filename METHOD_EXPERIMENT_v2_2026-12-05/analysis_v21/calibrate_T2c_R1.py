"""Precise power/FPR calibration for T2c (protocol v3 section 4): p_in=0.11, p_out=0.0325.

Detector: R1 (max Louvain Q over 5 seeds, observed and null alike). 40 SBM graphs and
40 Chung-Lu null graphs; 50 double-edge-swap rewirings per graph. Writes calibration_T2c_R1.txt.
Usage: python -I calibrate_T2c_R1.py
"""

import os
import random
import sys

import numpy as np

# WHY: python -I drops the script directory from sys.path, so add it explicitly.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate_T2_v21_R1 as cal  # noqa: E402

P_IN, P_OUT = 0.11, 0.0325
SEED = 20261211
cal.N_GRAPHS = 40
cal.N_REWIRE = 50

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "calibration_T2c_R1.txt")


def main() -> None:
    rnd = random.Random(SEED)
    z_sbm = [cal.z_score(cal.sbm(P_IN, P_OUT, rnd), rnd) for _ in range(cal.N_GRAPHS)]
    z_null = []
    for _ in range(cal.N_GRAPHS):
        ref = cal.sbm(P_IN, P_OUT, rnd)
        deg = [ref.degree(i) for i in range(cal.N)]
        z_null.append(cal.z_score(cal.chung_lu_like(deg, rnd), rnd))
    power = float(np.mean(np.array(z_sbm) >= 1.645))
    fpr = float(np.mean(np.array(z_null) >= 1.645))
    se_power = float(np.sqrt(power * (1 - power) / cal.N_GRAPHS))
    se_fpr = float(np.sqrt(fpr * (1 - fpr) / cal.N_GRAPHS))
    lines = [
        "Калибровка T2c (протокол v3, раздел 4), детектор R1",
        f"SBM: sizes={cal.SIZES}, p_in={P_IN}, p_out={P_OUT}, graphs={cal.N_GRAPHS}, seed={SEED}",
        f"null: Chung-Lu with SBM degrees, graphs={cal.N_GRAPHS}",
        f"rewirings per graph={cal.N_REWIRE}, detector=max Louvain Q (5 seeds, same for observed and null)",
        f"z SBM: mean={np.mean(z_sbm):.2f}, median={np.median(z_sbm):.2f}",
        f"z null: mean={np.mean(z_null):.2f}, median={np.median(z_null):.2f}",
        f"POWER at 5% (one-sided) = {power:.2f} (SE {se_power:.2f})",
        f"FPR on null = {fpr:.2f} (SE {se_fpr:.2f})",
    ]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
