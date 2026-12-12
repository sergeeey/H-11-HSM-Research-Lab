"""Guaranteed profiles for POMDP policies that branch on the alarm (01.12.2026).

Same model as pomdp_profiles.py (T=8, d=0.1, q=0.2, repair r=0.8 on alarm; true sensor (a,f)).
Policy class (kappa0, kappa1): diagnose iff nominal belief b_nom <= threshold, where the threshold is
kappa0 if the last observation was not an alarm (or none yet) and kappa1 if it was an alarm.
Nominal sensor theta0 = (0.6, 0.0). Profiles: A = E[G-steps], C = P(G at T).
Guaranteed profile: coordinatewise min over the scenario set; Pareto set over the policy class.
"""

import itertools

T = 8
d, q, r = 0.1, 0.2, 0.8
THETA0 = (0.6, 0.0)
SCEN = [(a, f) for a in (0.3, 0.6, 1.0) for f in (0.0, 0.2, 0.5)]
K0 = [0.5, 0.8, 1.0]
K1 = [0.0, 0.2, 0.5, 0.8, 1.0]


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


def run(k0, k1, scen):
    a, f = scen

    def rec(t, pG, pB, bn, last):
        # last: None (no obs yet), 0 or 1 (last observation)
        if t == T:
            return pG + pB * 0.0, pG
        thr = k1 if last == 1 else k0
        u = 1 if bn <= thr + 1e-12 else 0
        if u == 0:
            npG = pG * (1 - d)
            npB = pB + pG * d
            bn2 = nominal_update(bn, 0, None)
            A_, C_ = rec(t + 1, npG, npB, bn2, last)  # no observation: last unchanged
            return npG + A_, C_
        bmid_pG = pG * (1 - d)
        bmid_pB = pB + pG * d
        dmg_pG = bmid_pG * (1 - q)
        dmg_pB = bmid_pB + bmid_pG * q
        total_A = 0.0
        total_C = 0.0
        for y in (0, 1):
            py_G = dmg_pG * (f if y == 1 else 1 - f)
            py_B = dmg_pB * (a if y == 1 else 1 - a)
            end_G = py_G + (r * py_B if y == 1 else 0.0)
            end_B = py_B - (r * py_B if y == 1 else 0.0)
            bn2 = nominal_update(bn, 1, y)
            A_, C_ = rec(t + 1, end_G, end_B, bn2, y)
            total_A += end_G + A_
            total_C += C_
        return total_A, total_C

    return rec(0, 1.0, 0.0, 1.0, None)


if __name__ == "__main__":
    table = {}
    for k0, k1 in itertools.product(K0, K1):
        for s in SCEN:
            table[(k0, k1, s)] = run(k0, k1, s)
    pol = [(k0, k1) for k0, k1 in itertools.product(K0, K1)]
    guar = {
        p: (min(table[(*p, s)][0] for s in SCEN), min(table[(*p, s)][1] for s in SCEN)) for p in pol
    }

    # Pareto set of guaranteed profiles
    def dominated(p):
        return any(
            (guar[o][0] >= guar[p][0] and guar[o][1] >= guar[p][1]) and guar[o] != guar[p]
            for o in pol
        )

    pareto = sorted([p for p in pol if not dominated(p)], key=lambda p: -guar[p][0])
    print("Pareto set of guaranteed profiles (k0, k1) -> (A_min, C_min):")
    for p in pareto:
        print(f"   {p}: ({guar[p][0]:.4f}, {guar[p][1]:.4f})")

    # does f change profiles for a policy branching on alarm?
    for p in [(0.8, 0.0), (0.8, 0.5), (0.5, 0.0)]:
        vals = [
            (s[1], round(table[(*p, s)][0], 5), round(table[(*p, s)][1], 5))
            for s in SCEN
            if s[0] == 0.6
        ]
        print(f"policy {p}, a=0.6, by f: {vals}")

    best_guar_A = max(guar[p][0] for p in pol)
    best_guar_C = max(guar[p][1] for p in pol)
    print(f"best guaranteed A over class: {best_guar_A:.4f}; best guaranteed C: {best_guar_C:.4f}")
    for s in SCEN:
        bA = max(table[(*p, s)][0] for p in pol)
        bC = max(table[(*p, s)][1] for p in pol)
        print(
            f"   scenario {s}: oracle A={bA:.4f} (gap {bA - best_guar_A:+.4f}), oracle C={bC:.4f} (gap {bC - best_guar_C:+.4f})"
        )
