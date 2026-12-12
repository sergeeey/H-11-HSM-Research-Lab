"""Two-state POMDP for diagnosis with noisy alarm (01.12.2026).

Hidden state X in {G, B}, start G (belief b = P(G)). Reward 1 per step where hidden state is G at step end.
Per step: natural degradation G->B (d). Action u in {0,1}:
  u = 0: no observation.
  u = 1: diagnostic damage G->B (q); observation Y in {0,1}: P(Y=1|B)=a (detection), P(Y=1|G)=f (false alarm).
         On alarm (Y=1) repair is applied: B->G with probability r (automatic repair on alarm).
Belief b = P(G) before the step. Value V_T(b) = max over u of expected reward + continuation.
Also computed:
  V_forced(T) : always u = 1 (no adaptivity), value from b=1
  V_never(T)  : always u = 0
  V_perfect   : the same DP with a=1, f=0 and repair r' = a*r (perfect-information reference)

Functional-sufficiency test: for the FORCED policy the alarm does not feed back into actions, so the
hidden-state dynamics depend only on the effective repair a*r (false alarms repair nothing in G).
Check: V_forced(a, f, r) equals V_forced(1, 0, a*r) for all tested (a, f).
"""

import numpy as np

GRID = np.linspace(0.0, 1.0, 2001)


def interp(v, b):
    return np.interp(b, GRID, v)


def step_outcome(b, d, q, a, f, r):
    """Return reward, list of (prob_y, belief_next) for action u=1 at belief b (arrays)."""
    bmid = b * (1 - d)  # P(G) after natural degradation
    # after diagnosis damage
    pG_y = {}
    pB_y = {}
    for y, py_given_G, py_given_B in ((1, f, a), (0, 1 - f, 1 - a)):
        pG = bmid * (1 - q) * py_given_G
        pB = (1 - bmid * (1 - q)) * py_given_B
        pG_y[y] = pG
        pB_y[y] = pB
    # repair on alarm: B -> G with prob r
    end_G = {}
    end_G[1] = pG_y[1] + r * pB_y[1]
    end_G[0] = pG_y[0]
    reward = end_G[1] + end_G[0]
    total_y = {y: pG_y[y] + pB_y[y] for y in (0, 1)}
    belief_next = {}
    for y in (0, 1):
        with np.errstate(divide="ignore", invalid="ignore"):
            pg_post = np.where(total_y[y] > 0, end_G[y] / total_y[y], 0.0)
        belief_next[y] = pg_post
    return reward, [(total_y[y], belief_next[y]) for y in (0, 1)]


def value_tables(T, d, q, a, f, r, forced=None):
    V = np.zeros_like(GRID)  # V_0 = 0
    for _ in range(T):
        b = GRID
        # u = 0
        bmid0 = b * (1 - d)
        v0 = bmid0 + interp(V, bmid0)
        # u = 1
        rew1, parts = step_outcome(b, d, q, a, f, r)
        v1 = rew1 + sum(py * interp(V, bn) for py, bn in parts)
        if forced == 0:
            V = v0
        elif forced == 1:
            V = v1
        else:
            V = np.maximum(v0, v1)
    return V


def at_b1(V):
    return float(np.interp(1.0, GRID, V))


if __name__ == "__main__":
    d, q = 0.1, 0.2
    print("(1) forced value depends only on a*r ? (T=1..10)")
    worst = 0.0
    for T in range(1, 11):
        for a, f, r in [(0.5, 0.0, 0.8), (0.8, 0.0, 0.5), (0.5, 0.2, 0.8), (0.9, 0.3, 0.4)]:
            v = at_b1(value_tables(T, d, q, a, f, r, forced=1))
            ref = at_b1(value_tables(T, d, q, 1.0, 0.0, a * r, forced=1))
            worst = max(worst, abs(v - ref))
    print(f"   max |V_forced(a,f,r) - V_forced(1,0,ar)| over tests = {worst:.2e}")

    print("(2) optimal POMDP value vs perfect-information value and vs never")
    for T in (2, 5, 10, 20):
        row = []
        for a, f in [(1.0, 0.0), (0.5, 0.0), (0.5, 0.2)]:
            r = 0.8
            vo = at_b1(value_tables(T, d, q, a, f, r))
            vn = at_b1(value_tables(T, d, q, a, f, r, forced=0))
            vf = at_b1(value_tables(T, d, q, a, f, r, forced=1))
            row.append(
                f"(a={a},f={f}): opt={vo:.4f} never={vn:.4f} forced={vf:.4f} VOI={vo - vn:+.4f}"
            )
        print(f"   T={T}: " + " | ".join(row))
