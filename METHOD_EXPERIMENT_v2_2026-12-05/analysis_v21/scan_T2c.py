"""Power/FPR scan for weak-contrast T2c candidates (protocol v3 section 4). Uses the R1 detector.

Usage: python -I scan_T2c.py <p_in> <p_out>
"""

import os
import random
import sys

import numpy as np

# WHY: python -I drops the script directory from sys.path, so add it explicitly.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate_T2_v21_R1 as cal  # noqa: E402

p_in, p_out = float(sys.argv[1]), float(sys.argv[2])
cal.N_GRAPHS = 20
cal.N_REWIRE = 30
rnd = random.Random(20261210)
z_sbm = [cal.z_score(cal.sbm(p_in, p_out, rnd), rnd) for _ in range(cal.N_GRAPHS)]
z_null = []
for _ in range(cal.N_GRAPHS):
    ref = cal.sbm(p_in, p_out, rnd)
    deg = [ref.degree(i) for i in range(cal.N)]
    z_null.append(cal.z_score(cal.chung_lu_like(deg, rnd), rnd))
power = float(np.mean(np.array(z_sbm) >= 1.645))
fpr = float(np.mean(np.array(z_null) >= 1.645))
print(
    f"p_in={p_in} p_out={p_out} power={power:.2f} fpr={fpr:.2f} "
    f"z_sbm_mean={np.mean(z_sbm):.2f} z_null_mean={np.mean(z_null):.2f}"
)
