"""Reversibility of guaranteed functional potential under committed diagnosis, with parametrised regeneration.
Model: T=3, base budget B=2, scenarios S0 (diagnosing a healthy system damages it) and S1 (damage before step 2).
Regeneration action r_t (decided per step, t>=tau): costs c budget, gives g budget (applied before the diagnostic decision).
Policy: step0 diagnostic bit; steps1,2: diagnostic bit per observation key (unknown/H/D) + regeneration bit.
Guarantee: profile v is guaranteed by a policy iff min over scenarios of (A,B) >= v coordinatewise (as in dyn_robust_cycle9).
Recovery: committed (forced d0=1) set equals optional set with the same regeneration parameters.
Exact enumeration of 2^9 policies per setting. Output: grid of (c,g,tau) -> full recovery or lost profiles.
"""
import itertools

T, B0 = 3, 2

def simulate(p, scen, c, g, tau):
    state, budget, last_obs, A = 'H', B0, None, 0
    for t in range(T):
        if t == 1 and scen == 'S1' and state == 'H':
            state = 'D'
        if t == 0:
            d, r = p['d0'], 0
        else:
            key = 0 if last_obs is None else (1 if last_obs == 'D' else 2)
            d, r = p['d'][t][key], p['r'][t]
        if t >= tau and r and budget >= c:
            budget += g - c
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
    for bits in itertools.product([0, 1], repeat=9):
        d0 = 1 if forced0 else bits[0]
        d = {1: (bits[1], bits[2], bits[3]), 2: (bits[4], bits[5], bits[6])}
        r = {1: bits[7], 2: bits[8]}
        yield {'d0': d0, 'd': {0: (d0,), 1: d[1], 2: d[2]}, 'r': {0: 0, 1: r[1], 2: r[2]}}

def guaranteed(forced0, c, g, tau):
    G = set()
    for p in policies(forced0):
        a = [simulate(p, s, c, g, tau) for s in ('S0', 'S1')]
        G.add((min(x[0] for x in a), min(x[1] for x in a)))
    return G

def dominated(v, S):
    return any(w[0] >= v[0] and w[1] >= v[1] for w in S)

rows = []
for c in (0, 1):
    for g in (0, 1, 2):
        for tau in (1, 2):
            Go = guaranteed(False, c, g, tau)
            Gf = guaranteed(True, c, g, tau)
            lost = sorted(v for v in Go if not dominated(v, Gf))
            rows.append((c, g, tau, len(Go), len(Gf), lost))
            print(f"c={c} g={g} tau={tau}: optional={sorted(Go)} committed={sorted(Gf)} lost={lost}")
full = [(c, g, tau) for c, g, tau, _, _, lost in rows if not lost]
print("full recovery settings (c, g, tau):", full)
