"""Question 5 (HSM mission): when is a loss of guaranteed functional potential caused by a committed
reorganisation (forced diagnostic at step 0) reversible?
Model: same as dyn_reachable_cycle4 (T=3, budget B=2, scenarios S0 and S1; diagnosis of a healthy system
damages it in S0). Added environment property REGEN: if True, a 'regen' action at steps 1..2 costs nothing
and returns +1 budget (structural regeneration of resource). Exact enumeration of all policies, guarantee =
coordinate-wise minimum over scenarios (as in dyn_robust_cycle9). Tests whether the profile lost under
commitment is recovered when REGEN is available, and at which step regeneration becomes too late.
"""
import itertools
from fractions import Fraction

T, B = 3, 2

def simulate(policy, scen, regen):
    state, budget, last_obs, A = 'H', B, None, 0
    for t in range(T):
        if t == 1 and scen == 'S1' and state == 'H':
            state = 'D'
        if t == 0:
            d = policy[0][0]
            r = 0
        else:
            key = 0 if last_obs is None else (1 if last_obs == 'D' else 2)
            d = policy[t][key]
            r = policy[t][3] if regen else 0
        if regen and t >= 1 and r:
            budget += 1                      # structural regeneration (free action)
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

def policies(forced0):
    for bits in itertools.product([0, 1], repeat=8):
        d0 = 1 if forced0 else bits[0]
        p = {0: (d0,), 1: (bits[1], bits[2], bits[3], bits[4]), 2: (bits[5], bits[6], bits[7], 0)}
        yield p

def guaranteed(forced0, regen):
    G = set()
    for p in policies(forced0):
        a = [simulate(p, s, regen) for s in ['S0', 'S1']]
        G.add((min(x[0] for x in a), min(x[1] for x in a)))
    return G

def dominated(v, S):
    return any(w[0] >= v[0] and w[1] >= v[1] for w in S)

Gopt_noregen = guaranteed(False, False)
Gforced_noregen = guaranteed(True, False)
Gopt_regen = guaranteed(False, True)
Gforced_regen = guaranteed(True, True)

lost_noregen = sorted(v for v in Gopt_noregen if not dominated(v, Gforced_noregen))
lost_regen = sorted(v for v in Gopt_regen if not dominated(v, Gforced_regen))
print("optional, no regen:  ", sorted(Gopt_noregen))
print("forced t=0, no regen:", sorted(Gforced_noregen), " lost:", lost_noregen)
print("optional, regen:     ", sorted(Gopt_regen))
print("forced t=0, regen:   ", sorted(Gforced_regen), " lost:", lost_regen)
rec = [v for v in lost_noregen if dominated(v, Gforced_regen)]
print("profiles lost without regen but recovered with regen:", rec)
