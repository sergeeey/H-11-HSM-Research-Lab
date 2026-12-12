"""Sanity check of pomdp_profiles.py: does the true false-alarm rate f change the profiles?
Also checks that the branch probabilities sum to the probability of the history (no leakage).
"""

import pomdp_profiles as P

for kappa in (0.5, 0.8):
    for scen in [(0.6, 0.0), (0.6, 0.2), (0.6, 0.5), (1.0, 0.0), (1.0, 0.5)]:
        A, C = P.run(kappa, scen)
        print(f"kappa={kappa} scen={scen}: A={A:.6f}, C={C:.6f}")


# total probability check: with kappa=1 (always diagnose), P(G) and P(B) must sum to 1 at the end
def total_mass(kappa, scen):
    # replicate the recursion with a sink to measure total probability mass
    import itertools

    T = P.T
    d, q, r = P.d, P.q, P.r
    a, f = scen

    def rec(t, pG, pB, bn):
        if t == T:
            return pG + pB
        u = 1 if bn <= kappa + 1e-12 else 0
        if u == 0:
            npG = pG * (1 - d)
            npB = pB + pG * d
            return rec(t + 1, npG, npB, P.nominal_update(bn, 0, None, P.THETA0))
        bmid_pG = pG * (1 - d)
        bmid_pB = pB + pG * d
        dmg_pG = bmid_pG * (1 - q)
        dmg_pB = bmid_pB + bmid_pG * q
        s = 0.0
        for y in (0, 1):
            py_G = dmg_pG * (f if y == 1 else 1 - f)
            py_B = dmg_pB * (a if y == 1 else 1 - a)
            end_G = py_G + (r * py_B if y == 1 else 0.0)
            end_B = py_B - (r * py_B if y == 1 else 0.0)
            s += rec(t + 1, end_G, end_B, P.nominal_update(bn, 1, y, P.THETA0))
        return s

    return rec(0, 1.0, 0.0, 1.0)


print(
    "total probability mass (should be 1):",
    round(total_mass(1.0, (0.6, 0.2)), 10),
    round(total_mass(0.8, (1.0, 0.5)), 10),
)
