"""Generalisation of dyn_reversibility_params.py over horizon T and base budget B0.
Same model: diagnosis costs 1 budget; damage in S0 on diagnosis; S1 damage at step 1; regeneration (c,g) from step tau.
Policies: full enumeration over d_t (diagnostic bit per observation key) and r_t (regen bit) for t>=1, forced d0 for committed.
Output: for each (T,B0,c,g,tau) whether committed set dominates optional set (full recovery).
"""
import itertools

def simulate(p, scen, T, B0, c, g, tau):
    state, budget, last_obs, A = 'H', B0, None, 0
    for t in range(T):
        if t == 1 and scen == 'S1' and state == 'H':
            state = 'D'
        if t == 0:
            d, r = p[0][0], 0
        else:
            key = 0 if last_obs is None else (1 if last_obs == 'D' else 2)
            d, r = p[t][1][key], p[t][0]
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

def policies(T, forced0):
    # per step t>=1: regen bit + diagnostic bit for 3 keys; step 0: diagnostic bit
    per = 1 + 3
    nbits = 1 + per * (T - 1)
    for bits in itertools.product([0, 1], repeat=nbits):
        p = {}
        d0 = 1 if forced0 else bits[0]
        p[0] = (d0,)
        k = 1
        for t in range(1, T):
            r = bits[k]; dk = bits[k + 1:k + 4]; k += 4
            p[t] = (r, dk)
        yield p

def guaranteed(T, B0, c, g, tau, forced0):
    G = set()
    for p in policies(T, forced0):
        a = [simulate(p, s, T, B0, c, g, tau) for s in ('S0', 'S1')]
        G.add((min(x[0] for x in a), min(x[1] for x in a)))
    return G

def dominated(v, S):
    return any(w[0] >= v[0] and w[1] >= v[1] for w in S)

for T in (3, 4):
    for B0 in (1, 2, 3):
        for c in (0, 1):
            for g in (0, 1, 2, 3):
                for tau in (1, 2):
                    Go = guaranteed(T, B0, c, g, tau, False)
                    Gf = guaranteed(T, B0, c, g, tau, True)
                    lost = sorted(v for v in Go if not dominated(v, Gf))
                    print(f"T={T} B0={B0} c={c} g={g} tau={tau}: lost={lost}")
