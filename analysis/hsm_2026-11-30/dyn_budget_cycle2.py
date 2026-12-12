"""Cycle 2 (dynamic, budgeted, with natural degradation). Exact recursion, no sampling.
States H (healthy) / D (damaged). Each step: if H, becomes D w.p. g (natural degradation, after the step's action).
Reward +1 per step in H (evaluated at the start of the step).
Actions: wait | diagnose (cost 1 budget; reveals true state exactly; diagnosing a healthy system damages it w.p. q)
         | repair (only if known D: cost 1 budget; restores H w.p. r).
Belief p = P(D) before the action. Budget b integer, horizon T.
Compare: OPT (full recursion) vs NODIAG (never diagnose) vs LOCAL (diagnose iff belief p > 0.5, repair when known D).
Question: does information (diagnosis) raise or lower the attainable reward, and when does a locally sensible rule fail?
"""
from functools import lru_cache
import itertools, json

def make(T, g, q, r):
    @lru_cache(None)
    def V(t, p, b, opt_mode):
        # opt_mode: 'opt' = full optimisation; 'nodiag' = no diagnosis; 'local' = threshold rule
        if t == T:
            return 0.0
        pH = 1 - p
        # value of next state after natural degradation of healthy mass
        def after(p_now):
            return p_now + (1 - p_now) * g  # prob D next step, from current belief
        acts = ['wait']
        if opt_mode == 'opt':
            acts += ['diagnose'] if b >= 1 else []
        elif opt_mode == 'local':
            acts += ['diagnose'] if (b >= 1 and p > 0.5) else []
        best = -1e9
        for a in acts:
            if a == 'wait':
                val = pH * 1.0 + V(t + 1, after(p), b, opt_mode)
                best = max(best, val)
            elif a == 'diagnose':
                # outcomes: true H (prob pH) -> diagnosing damages w.p. q; true D (prob p) -> known D
                tot = 0.0
                # case true H: reward 1 this step only if not damaged during diagnosis (treat diagnosis as the step's action; reward accrues while H at start)
                # reward 1 at start (H), then damage w.p. q during diagnosis, then natural degradation g on healthy mass
                for outcome, w in [('H', pH * (1 - q)), ('D', pH * q + p)]:
                    if outcome == 'H':
                        # known healthy, no repair needed; next belief = g-degradation
                        tot += w * (1.0 + V(t + 1, g, b - 1, opt_mode))
                    else:
                        # known damaged: choose repair if budget allows, else nothing
                        if b - 1 >= 1:
                            rep = r * (1 + V(t + 1, 0.0, b - 2, opt_mode)) + (1 - r) * V(t + 1, 1.0, b - 2, opt_mode)
                        else:
                            rep = V(t + 1, 1.0, b - 1, opt_mode)
                        tot += w * rep
                best = max(best, tot)
        return best
    return V

def run(T, g, q, r, B):
    V = make(T, g, q, r)
    return {
        'opt': V(0, 0.0, B, 'opt'),  # same initial belief p=0 for all policies (fixed E23 start mismatch)
        'local': V(0, 0.0, B, 'local'),
        'nodiag': V(0, 0.0, 0, 'opt'),
    }

rows = []
for T, B, g, q, r in itertools.product([3, 4, 5], [1, 2, 3], [0.1, 0.3], [0.05, 0.2], [0.5, 1.0]):
    res = run(T, g, q, r, B)
    rows.append({"T": T, "B": B, "g": g, "q": q, "r": r, **{k: round(v, 6) for k, v in res.items()}})
df_neg = [x for x in rows if x['opt'] < x['nodiag'] - 1e-9]
df_loc = [x for x in rows if x['local'] < x['opt'] - 1e-9]
print("instances", len(rows))
print("opt < nodiag (diagnosis hurts globally despite being available):", len(df_neg))
print("local rule strictly worse than optimum:", len(df_loc))
for x in sorted(df_loc, key=lambda x: x['opt'] - x['local'], reverse=True)[:5]:
    print(x)
json.dump(rows, open("out/dyn_budget_cycle2.json", "w"))
