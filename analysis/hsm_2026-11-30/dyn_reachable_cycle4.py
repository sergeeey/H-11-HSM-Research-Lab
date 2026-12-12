"""Cycle 4: cycle-3 enumeration plus diagnostic-induced damage on the S0 branch (deterministic, not averaged q).
Question: does the reachable profile set shrink when diagnosis can itself damage a healthy system?"""
import itertools
from fractions import Fraction
T, BUDGET = 3, 2

def simulate(policy, scen):
    state, budget, last_obs, A = 'H', BUDGET, None, 0
    for t in range(T):
        if t == 1 and scen == 'S1' and state == 'H':
            state = 'D'
        d = policy[0][0] if t == 0 else policy[t][0 if last_obs is None else (1 if last_obs == 'D' else 2)]
        if d and budget >= 1:
            budget -= 1
            last_obs = state
            if state == 'H' and scen == 'S0':
                state = 'D'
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
print("no-diagnosis profiles:", sorted(R0))
print("diagnosis profiles (distinct):", sorted(R1))
lost = [v for v in R0 if not any(w[0] >= v[0] and w[1] >= v[1] for w in R1)]
print("no-diagnosis profiles lost (not weakly dominated by any diagnosis profile):", lost)
