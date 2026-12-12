"""Guaranteed functional profiles for a POMDP with uncertain sensor (01.12.2026).

Hidden state X in {G,B}, start G. Per step: natural G->B (d). If diagnose (u=1): damage G->B (q); observation
Y with P(Y=1|B)=a, P(Y=1|G)=f (true sensor theta=(a,f)); on alarm repair B->G with prob r (automatic).
Reward per step: 1 if hidden state is G at step end.

Policies: threshold rules on the NOMINAL belief b_nom = P_nom(G | history) computed with nominal sensor
theta0 = (0.6, 0.0): u = 1 iff b_nom <= kappa. kappa=0: never diagnose (almost surely); kappa=1: always.

Profile of policy pi under scenario theta: A(pi,theta) = E[number of G-steps], C(pi,theta) = P(G at T).
Guaranteed profile: (min_theta A, min_theta C) over scenario set Theta.
Oracle profile for scenario theta: best kappa with nominal model = theta (agent knows the true sensor).
Gap = oracle minus guaranteed, per coordinate: the cost of robustness.
Exact computation by enumerating observation histories (T small).
"""

import itertools

T = 8
d, q, r = 0.1, 0.2, 0.8
THETA0 = (0.6, 0.0)
SCEN = [(a, f) for a in (0.3, 0.6, 1.0) for f in (0.0, 0.2)]
KAPPAS = [0.0, 0.2, 0.5, 0.8, 1.0]


def nominal_update(bn, u, y, th):
    """Nominal belief update after action u and observation y (None if u=0)."""
    a, f = th
    bmid = bn * (1 - d)
    if u == 0:
        return bmid
    pG = bmid * (1 - q) * (f if y == 1 else 1 - f)
    pB = (1 - bmid * (1 - q)) * (a if y == 1 else 1 - a)
    endG = pG + (r * pB if y == 1 else 0.0)
    tot = pG + pB
    return endG / tot if tot > 0 else 0.0


def run(kappa, scen):
    """Return (A, C): expected G-steps and P(G at T) under true sensor scen; policy from nominal THETA0."""

    def rec(t, pG, pB, bn):
        # returns (expected G-steps from t to T, P(G at T) contribution as sum) as tuple of floats
        if t == T:
            return pG, pG  # reward accumulates G-probability at end, C=pG
        u = 1 if bn <= kappa + 1e-12 else 0
        if u == 0:
            npG = pG * (1 - d)
            npB = pB + pG * d
            bn2 = nominal_update(bn, 0, None, THETA0)
            A_, C_ = rec(t + 1, npG, npB, bn2)
            return npG + A_, C_
        # u = 1: damage then observation then repair on alarm (true sensor)
        a, f = scen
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
            # reward at step end
            step_reward = end_G
            bn2 = nominal_update(bn, 1, y, THETA0)
            A_, C_ = rec(t + 1, end_G, end_B, bn2)
            total_A += step_reward + A_
            total_C += C_
        return total_A, total_C

    A, C = rec(0, 1.0, 0.0, 1.0)
    return A, C


if __name__ == "__main__":
    table = {}
    for kappa in KAPPAS:
        for th in SCEN:
            table[(kappa, th)] = run(kappa, th)
    print("per policy kappa and scenario: (A, C)")
    for kappa in KAPPAS:
        print(
            f"  kappa={kappa}:",
            {th: (round(table[(kappa, th)][0], 3), round(table[(kappa, th)][1], 3)) for th in SCEN},
        )
    # guaranteed set: per policy, min over scenarios per coordinate
    guar = {}
    for kappa in KAPPAS:
        guar[kappa] = (
            min(table[(kappa, th)][0] for th in SCEN),
            min(table[(kappa, th)][1] for th in SCEN),
        )
    print("guaranteed profiles (min over scenarios):")
    for kappa in KAPPAS:
        print(f"  kappa={kappa}: (A_min, C_min) = ({guar[kappa][0]:.4f}, {guar[kappa][1]:.4f})")
    # oracle profile for each scenario: best policy knowing the sensor is NOT the nominal (policy fixed on THETA0),
    # so oracle here = best over kappa for that scenario (policy chosen knowing scenario)
    print("oracle (scenario-known) best profile per scenario:")
    for th in SCEN:
        bestA = max(table[(k, th)][0] for k in KAPPAS)
        bestC = max(table[(k, th)][1] for k in KAPPAS)
        print(
            f"  theta={th}: best A={bestA:.4f}, best C={bestC:.4f}; gap to guaranteed (best guaranteed A, C):"
        )
    bestGA = max(guar[k][0] for k in KAPPAS)
    bestGC = max(guar[k][1] for k in KAPPAS)
    print(f"best guaranteed over policies: A={bestGA:.4f}, C={bestGC:.4f}")
    for th in SCEN:
        bestA = max(table[(k, th)][0] for k in KAPPAS)
        bestC = max(table[(k, th)][1] for k in KAPPAS)
        print(
            f"  scenario {th}: oracle A={bestA:.4f} (gap {bestA - bestGA:+.4f}); oracle C={bestC:.4f} (gap {bestC - bestGC:+.4f})"
        )
