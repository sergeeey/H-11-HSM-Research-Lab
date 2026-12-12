"""Scaling exponent of p*(T) in the three-state model (temporal_multistate.py), large T.
Fits log p*(T) ~ -alpha log T + const over T in [100, 3200] for several parameter sets.
Compares with the two-state law p*(T) ~ C/T (alpha = 1).
"""

import math

import numpy as np

from temporal_multistate import threshold

for d1, d2, q in [(0.1, 0.2, 0.2), (0.05, 0.1, 0.3), (0.2, 0.2, 0.1)]:
    Ts = [100, 200, 400, 800, 1600, 3200]
    ps = []
    for T in Ts:
        s = threshold(T, d1, d2, q)
        ps.append(s)
    if any(s is None for s in ps):
        print(f"d1={d1} d2={d2} q={q}: threshold missing for some T")
        continue
    x = np.array([math.log(T) for T in Ts])
    y = np.array([math.log(s) for s in ps])
    slope = np.polyfit(x, y, 1)[0]
    local = [-(y[i + 1] - y[i]) / (x[i + 1] - x[i]) for i in range(len(x) - 1)]
    print(f"d1={d1} d2={d2} q={q}: p*(T) = {[round(s, 6) for s in ps]}")
    print(f"   local exponents: {[round(a, 4) for a in local]}; fitted alpha = {-slope:.4f}")
