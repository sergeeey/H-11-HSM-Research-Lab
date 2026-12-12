"""Adaptive continuous model: independent verification (02.12.2026).

Adaptive policy (full observation, instant free reallocation, per-state budget S):
  D1: return to G at rate S (all budget to early repair); D2: return to G at rate S (deep repair).
  G -> D1 at rate d; D1 -> D2 at rate e (still present).
Claims to verify:
  A1. g'(t) = S(1-g) - d g exactly, where g = P(G), independent of e.
  A2. pi_G = S/(S+d); g(t) = pi + (g0-pi) exp(-(S+d)t).
  A3. optimality: for every admissible policy u1(t), u2(t) in [0,S] (per-state return rates),
      g_policy(t) <= g_adaptive(t) for all t (comparison principle, pointwise in time).
  A4. static optimum (r1+r2 <= S) never beats the adaptive value.
  A5. lumpability: if ALL damaged states return to G at the same rate c, the stationary
      availability is c/(c+d) for ANY internal topology; if return rates differ, it depends on it.

Run:  python adaptive_check.py
"""

import numpy as np

from continuous_check import stationary, generator, piG_formula, r2_star


def adaptive_generator(d, e, S):
    return np.array(
        [
            [-d, d, 0.0],
            [S, -(S + e), e],
            [S, 0.0, -S],
        ]
    )


def simulate(d, e, S, policy, g0=0.0, p10=0.0, T=10.0, dt=1e-3):
    """Euler integration of (g, p1, p2) with per-state return rates u1(t), u2(t)."""
    n = int(T / dt)
    g, p1, p2 = g0, p10, 1.0 - g0 - p10
    out = np.empty(n + 1)
    out[0] = g
    for k in range(n):
        t = k * dt
        u1, u2 = policy(t)
        dg = u1 * p1 + u2 * p2 - d * g
        dp1 = d * g - (u1 + e) * p1
        dp2 = e * p1 - u2 * p2
        g, p1, p2 = g + dt * dg, p1 + dt * dp1, p2 + dt * dp2
        out[k + 1] = g
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(3)

    print("== A1/A2. adaptive chain: stationary pi_G and e-independence ==")
    d, S = 0.3, 1.0
    for e in (0.05, 0.5, 1.0, 3.0, 10.0):
        pi = stationary(adaptive_generator(d, e, S))[0]
        print(f"   e={e:6.2f}: numeric pi_G={pi:.12f}  S/(S+d)={S / (S + d):.12f}")

    print("\n== A2. closed-form solution g(t) vs matrix exponential (e=1.0, g0=0) ==")
    Q = adaptive_generator(d, 1.0, S)
    evals, evecs = np.linalg.eig(Q.T)  # use Q^T acting on probabilities row vector
    p0 = np.array([1.0, 0.0, 0.0])
    worst = 0.0
    pi = S / (S + d)
    for t in (0.5, 1.0, 2.0, 5.0):
        M = np.linalg.matrix_power  # not used; use eig of Q directly
        ev, V = np.linalg.eig(Q)
        pt = (V @ np.diag(np.exp(ev * t)) @ np.linalg.inv(V)).T @ p0
        gform = pi + (0.0 - pi) * np.exp(-(S + d) * t)
        worst = max(worst, abs(pt[0].real - gform))
    print(f"   max |exact g(t) - closed form| over t: {worst:.2e}")

    print("\n== A3. comparison: random admissible policies never exceed the adaptive trajectory ==")
    T = 10.0
    adapt = simulate(d, 1.0, S, lambda t: (S, S), T=T)
    max_excess = -np.inf
    for trial in range(40):
        # piecewise constant random return rates in [0, S]
        breaks = np.sort(rng.uniform(0, T, 6))
        vals = rng.uniform(0, S, (7, 2))

        def pol(t, breaks=breaks, vals=vals):
            idx = int(np.searchsorted(breaks, t))
            return vals[idx, 0], vals[idx, 1]

        traj = simulate(d, 1.0, S, pol, T=T)
        max_excess = max(max_excess, float(np.max(traj - adapt)))
    print(
        f"   max over 40 random policies and all t of (g_policy - g_adaptive): {max_excess:.2e} (<= 0 expected)"
    )

    print("\n== A4. static optimum (r1+r2<=S) vs adaptive value S/(S+d) ==")
    for e in (0.1, 0.5, 1.0, 2.0, 5.0):
        r2 = r2_star(e, S)
        st = piG_formula(d, e, S, r2)
        print(
            f"   e={e:4.1f}: static pi_G(r2*)={st:.6f} <= adaptive {S / (S + d):.6f}: {st <= S / (S + d) + 1e-12}"
        )

    print("\n== A5. lumpability on random damaged topologies ==")
    for n_dam in (2, 3, 4):
        for equal in (True, False):
            worsts = []
            for trial in range(20):
                m = n_dam + 1
                Q = np.zeros((m, m))
                q = rng.uniform(0.1, 1.0, n_dam)
                q = q / q.sum() * d
                Q[0, 1:] = q
                for i in range(1, m):
                    for j in range(1, m):
                        if i != j:
                            Q[i, j] = rng.uniform(0.0, 2.0)
                c = S
                for i in range(1, m):
                    Q[i, 0] = c if equal else rng.uniform(0.2, 2.0)
                for i in range(m):
                    Q[i, i] = -Q[i].sum() + Q[i, i]  # zero diagonal before
                    Q[i, i] = -np.sum(Q[i]) + Q[i, i]
                pi_num = stationary(Q - 0 * np.eye(m))[0]
                if equal:
                    worsts.append(abs(pi_num - S / (S + d)))
                else:
                    worsts.append(abs(pi_num - S / (S + d)))
            tag = "equal returns" if equal else "unequal returns"
            print(
                f"   damaged states={n_dam}, {tag:16s}: max |pi_G - S/(S+d)| over 20 topologies = {max(worsts):.3e}"
            )
