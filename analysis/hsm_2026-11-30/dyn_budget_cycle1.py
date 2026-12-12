"""Cycle 1 (dynamic, budgeted). Finite horizon T, two states {H (healthy), D (damaged)}, reward 1 per step in H.
Actions per step: wait | diagnose (costs 1 budget, reveals state exactly; if H, damage occurs w.p. q).
If diagnosed D: repair (costs 1 budget) restores H w.p. r.  Total budget B integer.
Global optimum = exact DP over (t, state, budget). Local (greedy) policy = diagnose at a step iff the
one-step expected reward gain of diagnosing exceeds 0 given the current known state (no lookahead).
Question: when is the locally useful diagnostic rule globally suboptimal?  Exact enumeration, no sampling.
"""
import itertools, json
from functools import lru_cache

def solve(T, B, q, r):
    @lru_cache(None)
    def V(t, s, b):  # optimal expected total reward from step t, true state s (known), budget b
        if t == T:
            return 0.0
        best = -1.0
        # wait
        ns = s
        val = (1.0 if s == 'H' else 0.0)
        best = max(best, val + V(t + 1, s, b) if s == 'H' else V(t + 1, s, b))
        # diagnose (needs 1 budget)
        if b >= 1:
            # reveal s now; repair if D and budget allows
            if s == 'H':
                # damage with prob q during diagnose step
                v = 1.0 * (1 - q) + q * V(t + 1, 'D', b - 1) + (1 - q) * V(t + 1, 'H', b - 1) - (1 - q) * 0.0
                # reward of this step counted as H-reward (1) when diagnosis leaves H; if damaged during diagnosis, step reward 0
                v = (1 - q) * (1 + V(t + 1, 'H', b - 1)) + q * (0 + V(t + 1, 'D', b - 1))
                best = max(best, v)
            else:  # D: diagnose, then optionally repair
                cont_rep = (r * (1 + V(t + 1, 'H', b - 2)) + (1 - r) * V(t + 1, 'D', b - 2)) if b >= 2 else -1
                cont_norep = V(t + 1, 'D', b - 1)
                best = max(best, cont_norep, cont_rep)
        return best
    return V(0, 'H', B)

def greedy(T, B, q, r):
    @lru_cache(None)
    def G(t, s, b):
        if t == T:
            return 0.0
        # local rule: diagnose iff immediate expected gain > 0 (gain = P(D) * repair benefit this step)
        if s == 'H':
            # diagnosing a healthy system has expected immediate cost q (damage) -> local rule waits
            return (1.0 + G(t + 1, 'H', b))
        else:
            if b >= 1:
                # diagnose-and-repair this step: immediate reward 0 (D), repair restores with r (applies next step)
                nxt = (r * (1 + G(t + 1, 'H', b - 2))) + (1 - r) * G(t + 1, 'D', b - 2) if b >= 2 else G(t + 1, 'D', b - 1)
                return nxt
            return G(t + 1, 'D', b)
    return G(0, 'H', B)

results = []
best_gap = None
for T in range(2, 7):
    for B in range(0, 5):
        for q in [0.05, 0.1, 0.2, 0.3]:
            for r in [0.5, 0.8, 1.0]:
                opt = solve(T, B, q, r)
                gr = greedy(T, B, q, r)
                if opt - gr > 1e-12:
                    results.append((opt - gr, T, B, q, r, opt, gr))
results.sort(reverse=True)
print("instances where the local rule is strictly suboptimal:", len(results))
for row in results[:6]:
    print("gap=%.4f T=%d B=%d q=%.2f r=%.2f opt=%.4f greedy=%.4f" % row)
json.dump([list(map(float, x)) for x in results[:20]], open("out/dyn_budget_cycle1.json", "w"))
