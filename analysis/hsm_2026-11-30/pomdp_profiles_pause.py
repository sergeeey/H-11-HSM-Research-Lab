"""Guaranteed profiles for POMDP policies with a PAUSE after alarm (01.12.2026).

Policy (k0, m): diagnose iff nominal belief b_nom <= k0 and no pause is active; after an alarm (y=1)
diagnosis is paused for m steps (no diagnostic damage, no observation). Repair on alarm stays automatic.
Model and scenarios as in pomdp_profiles_branch.py (T=8, d=0.1, q=0.2, r=0.8, nominal (0.6, 0)).
Checks whether false alarms (f) now change guaranteed profiles and which policies are Pareto-optimal.
"""

import itertools

T = 8
d, q, r = 0.1, 0.2, 0.8
THETA0 = (0.6, 0.0)
SCEN = [(a, f) for a in (0.3, 0.6, 1.0) for f in (0.0, 0.2, 0.5)]
K0 = [0.5, 0.8, 1.0]
M = [0, 1, 2]


def nominal_update(bn, u, y, th=THETA0):
    a, f = th
    bmid = bn * (1 - d)
    if u == 0:
        return bmid
    pG = bmid * (1 - q) * (f if y == 1 else 1 - f)
    pB = (1 - bmid * (1 - q)) * (a if y == 1 else 1 - a)
    endG = pG + (r * pB if y == 1 else 0.0)
    tot = pG + pB
    return endG / tot if tot > 0 else 0.0


def run(k0, m, scen):
    a, f = scen

    def rec(t, pG, pB, bn, pause):
        if t == T:
            return 0.0, pG
        can = pause == 0 and bn <= k0 + 1e-12
        u = 1 if can else 0
        newpause = max(pause - 1, 0)
        if u == 0:
            npG = pG * (1 - d)
            npB = pB + pG * d
            bn2 = nominal_update(bn, 0, None)
            A_, C_ = rec(t + 1, npG, npB, bn2, newpause)
            return npG + A_, C_
        bmid_pG = pG * (1 - d)
        bmid_pB = pB + pG * d
        dmg_pG = bmid_pG * (1 - q)
        dmg_pB = bmid_pB + bmid_pG * q
        total_A = total_C = 0.0
        for y in (0, 1):
            py_G = dmg_pG * (f if y == 1 else 1 - f)
            py_B = dmg_pB * (a if y == 1 else 1 - a)
            end_G = py_G + (r * py_B if y == 1 else 0.0)
            end_B = py_B - (r * py_B if y == 1 else 0.0)
            bn2 = nominal_update(bn, 1, y)
            np_ = m if y == 1 else newpause
            A_, C_ = rec(t + 1, end_G, end_B, bn2, np_)
            total_A += end_G + A_
            total_C += C_
        return total_A, total_C

    return rec(0, 1.0, 0.0, 1.0, 0)


if __name__ == "__main__":
    pol = list(itertools.product(K0, M))
    table = {(p, s): run(p[0], p[1], s) for p in pol for s in SCEN}
    guar = {
        p: (min(table[(p, s)][0] for s in SCEN), min(table[(p, s)][1] for s in SCEN)) for p in pol
    }

    def dominated(p):
        return any(
            guar[o][0] >= guar[p][0] and guar[o][1] >= guar[p][1] and guar[o] != guar[p]
            for o in pol
        )

    pareto = [p for p in pol if not dominated(p)]
    print("Pareto set of guaranteed profiles (k0, pause m) -> (A_min, C_min):")
    for p in sorted(pareto, key=lambda p: -guar[p][0]):
        print(f"   {p}: ({guar[p][0]:.5f}, {guar[p][1]:.5f})")

    print("effect of f (a=0.6) for pareto policies:")
    for p in pareto:
        vals = [(s[1], round(table[(p, s)][0], 5)) for s in SCEN if s[0] == 0.6]
        print(f"   {p}: A by f = {vals}")

    print("all policies: guaranteed (A_min, C_min):")
    for p in pol:
        print(f"   {p}: ({guar[p][0]:.5f}, {guar[p][1]:.5f})")
