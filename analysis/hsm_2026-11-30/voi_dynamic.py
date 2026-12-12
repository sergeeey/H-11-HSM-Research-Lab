"""Finite-horizon dynamic VOI of a state-changing diagnosis, exact (Fractions).

States: G (good), B (damaged). Reward 1 per step spent in G, 0 in B. Horizon T steps, start in G.
Each step the controller chooses diagnose (u=1) or not (u=0).
Dynamics per step (applied in this order):
  1. natural degradation: G -> B with probability d (always).
  2. if u = 1 (diagnose):
       diagnostic damage: G -> B with probability q (the measurement itself harms the system);
       detection: if the state is B, it is detected with probability a;
       repair: on detection, B -> G with probability r.
Reward is collected at the state reached after the step's transitions.

V_opt   = optimal value with diagnosis allowed.
V_nodiag = value of never diagnosing (u = 0 always).
VOI(T)  = V_opt - V_nodiag (>= 0 by construction, since V_opt includes V_nodiag).
Sign of the diagnostic effect: compare V_diag_forced (always diagnose) with V_nodiag.
We report both the optimal VOI and the forced-diagnosis difference, and where forced diagnosis hurts.
"""

from fractions import Fraction as Fr
from functools import lru_cache


def step_dist(state, u, d, q, a, r):
    """Return list of (next_state, prob) after one step."""
    out = {}

    def add(s, p):
        out[s] = out.get(s, 0) + p

    # natural degradation
    if state == "G":
        mid = [("B", d), ("G", 1 - d)]
    else:
        mid = [("B", Fr(1))]
    for s1, p1 in mid:
        if u == 0:
            add(s1, p1)
            continue
        # diagnosis: damage from G
        if s1 == "G":
            add("B", p1 * q)
            add("G", p1 * (1 - q))
        else:
            # already B: detection and repair
            add("G", p1 * a * r)
            add("B", p1 * (1 - a * r))
    return list(out.items())


def solve(T, d, q, a, r, forced=None):
    """Value from G at horizon T. forced = None (optimal), 0 (never diagnose), 1 (always diagnose)."""

    @lru_cache(maxsize=None)
    def V(t, state):
        if t == T:
            return Fr(0)
        best = None
        choices = (0, 1) if forced is None else (forced,)
        for u in choices:
            val = Fr(0)
            for ns, p in step_dist(state, u, d, q, a, r):
                reward = 1 if ns == "G" else 0
                val += p * (reward + V(t + 1, ns))
            if best is None or val > best:
                best = val
        return best

    return V(0, "G")


if __name__ == "__main__":
    d, q, a, r = Fr(1, 10), Fr(1, 10), Fr(1, 2), Fr(1, 2)
    for T in (1, 2, 3, 5):
        vo = solve(T, d, q, a, r)
        vn = solve(T, d, q, a, r, forced=0)
        vf = solve(T, d, q, a, r, forced=1)
        print(
            f"T={T}: V_opt={float(vo):.4f} V_nodiag={float(vn):.4f} V_forced={float(vf):.4f} VOI={float(vo - vn):+.4f}"
        )
