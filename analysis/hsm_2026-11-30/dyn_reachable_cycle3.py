"""Cycle 3 (rewritten after E24: the first version truncated its enumeration and was invalid).
Policies: at each step t in {0,1,2} a binary decision 'diagnose or wait' indexed by the known observation
(None at t=0; 'H' or 'D' at t>=1 from the last diagnosis). A diagnosis that finds D is followed by an automatic
repair if budget allows. Budget B=2; horizon T=3; scenarios S0 (no damage) and S1 (damage before step 2).
Profiles: A = steps spent healthy (expected over scenarios), B = 1 if budget is left at the end (reserve).
Enumerate ALL policies (2^(1+2+2) = 32 with diagnosis allowed; 1 without), exact fractions.
"""
import itertools
from fractions import Fraction
T, BUDGET = 3, 2

def simulate(policy, scen):
    state, budget, last_obs, A = 'H', BUDGET, None, 0
    for t in range(T):
        if t == 1 and scen == 'S1' and state == 'H':
            state = 'D'
        key = None if t == 0 else last_obs
        d = policy[t][0 if key is None else (1 if key == 'D' else 2)] if t > 0 else policy[0][0]
        if d and budget >= 1:
            budget -= 1
            last_obs = state
            if state == 'D' and budget >= 1:
                budget -= 1
                state = 'H'
        if state == 'H':
            A += 1
    return A, (1 if budget >= 1 else 0)

def policies(allow):
    if not allow:
        yield {0: (0,), 1: (0, 0, 0), 2: (0, 0, 0)}
        return
    for bits in itertools.product([0, 1], repeat=5):
        yield {0: (bits[0],), 1: (bits[1], bits[2], bits[2]), 2: (bits[3], bits[4], bits[4])}

def reachable(allow):
    S = set()
    for pol in policies(allow):
        a0, b0 = simulate(pol, 'S0'); a1, b1 = simulate(pol, 'S1')
        S.add((Fraction(a0 + a1, 2), Fraction(b0 + b1, 2)))
    return S

R0, R1 = reachable(False), reachable(True)
print("reachable profiles without diagnosis:", sorted(R0))
print("reachable profiles with diagnosis:    ", len(R1), "distinct; max A", max(v[0] for v in R1), "max B", max(v[1] for v in R1))
lost = [v for v in R0 if not any(w[0] >= v[0] and w[1] >= v[1] for w in R1)]
print("no-diagnosis profiles not weakly dominated by any diagnosis profile:", lost)
pareto_gain = [v for v in R1 if not any(w[0] >= v[0] and w[1] >= v[1] and w != v for w in R1)]
print("Pareto-optimal profiles with diagnosis:", sorted(pareto_gain))
