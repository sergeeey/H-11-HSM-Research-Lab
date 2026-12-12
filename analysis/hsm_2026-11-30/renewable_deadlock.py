"""Finite vs renewable resources, and deadlock in mutual restoration (02.12.2026).

Part A (finite budget). g' = a(t) - d g, a >= 0, int_0^inf a dt <= B.
  Claim: int_0^T g dt <= (B + g(0))/d for every T and every a. Proof: integrate the ODE,
  d int g = int a - g(T) + g(0) <= B + g(0) since g(T) >= 0.
  Consequence: long-run average (1/T) int_0^T g -> 0 for ANY policy when the budget is finite.

Part B (renewable inflow with an instantaneous cap). Average inflow abar, per-unit cap S:
  a(t) = min{S(1-g(t)), abar}. Claim: stationary g = min{abar/d, S/(S+d)}.
  Mixing instantaneous power (cap S) and total consumption (abar) gives the MINIMUM of the two bounds.

Part C (mutual restoration deadlock). Units U (G/D), sensors S (ok/bad), channel C (ok/bad).
  U: G -> D at d; D -> G at S if S=ok and C=ok.
  S: ok -> bad at phi; bad -> ok at rho_s if C=ok.
  C: ok -> bad at psi; bad -> ok at rho_c if S=ok, plus self-repair eps.
  Trap check: closed set {D, S=bad, C=bad} exists iff eps = 0 (no exit). Availability = P(U=G).

Run:  python renewable_deadlock.py
"""

import numpy as np

from continuous_check import stationary


def finite_budget_bound(seed=0, trials=20, T=20.0, dt=1e-3):
    rng = np.random.default_rng(seed)
    d = 0.4
    worst_ratio = 0.0
    for _ in range(trials):
        B = rng.uniform(0.5, 5.0)
        g0 = rng.uniform(0.0, 1.0)
        # random nonnegative inflow with total mass exactly B on [0, T] (front-loaded and noisy)
        n = int(T / dt)
        w = rng.exponential(1.0, n)
        a = B * w / (w.sum() * dt)
        g = g0
        integral = 0.0
        for k in range(n):
            integral += g * dt
            g = g + dt * (a[k] - d * g)
        bound = (B + g0) / d
        worst_ratio = max(worst_ratio, integral / bound)
    return worst_ratio


def renewable_stationary(abar, S, d, T=400.0, dt=1e-3, g0=0.9):
    g = g0
    for _ in range(int(T / dt)):
        a = min(S * (1 - g), abar)
        g = g + dt * (a - d * g)
    return g


def mutual_restoration(d, S, phi, rho_s, psi, rho_c, eps):
    # index: (U, Sens, Chan), U: 0 G, 1 D; Sens: 0 ok, 1 bad; Chan: 0 ok, 1 bad
    states = [(u, s, c) for u in (0, 1) for s in (0, 1) for c in (0, 1)]
    index = {st: i for i, st in enumerate(states)}
    n = len(states)
    Q = np.zeros((n, n))
    for u, s, c in states:
        i = index[(u, s, c)]
        # unit dynamics
        if u == 0:
            Q[i, index[(1, s, c)]] += d
        else:
            if s == 0 and c == 0:
                Q[i, index[(0, s, c)]] += S
        # sensor dynamics
        if s == 0:
            Q[i, index[(u, 1, c)]] += phi
        else:
            if c == 0:
                Q[i, index[(u, 0, c)]] += rho_s
        # channel dynamics
        if c == 0:
            Q[i, index[(u, s, 1)]] += psi
        else:
            rate = rho_c * (1 if s == 0 else 0) + eps
            if rate > 0:
                Q[i, index[(u, s, 0)]] += rate
    for i in range(n):
        Q[i, i] = -Q[i].sum()
    return Q, states, index


if __name__ == "__main__":
    print("== A. finite budget: sup over random inflows of int g / ((B+g0)/d) (must be <= 1) ==")
    print(f"   worst ratio over 20 random finite-budget policies: {finite_budget_bound():.4f}")

    print("\n== B. renewable inflow with cap S: stationary g vs min{abar/d, S/(S+d)} ==")
    S, d = 1.0, 0.3
    for abar in (0.05, 0.1, 0.2, 0.3, 0.5):
        g_num = renewable_stationary(abar, S, d)
        pred = min(abar / d, S / (S + d))
        print(
            f"   abar={abar:4.2f}: simulated g*={g_num:.5f}, predicted min{{abar/d, S/(S+d)}}={pred:.5f}"
        )

    print("\n== C. mutual restoration: availability with and without self-repair eps ==")
    d, S = 0.3, 1.0
    phi, rho_s, psi, rho_c = 0.2, 0.5, 0.2, 0.5
    for eps in (0.0, 0.05):
        Q, states, index = mutual_restoration(d, S, phi, rho_s, psi, rho_c, eps)
        pi = stationary(Q)
        avail = sum(pi[index[st]] for st in states if st[0] == 0)
        trap = pi[index[(1, 1, 1)]]
        print(
            f"   eps={eps}: stationary availability P(U=G)={avail:.6f}, "
            f"mass in trap state (D,bad,bad)={trap:.6f}"
        )
    print(
        "   trap check: closed set {(D,bad,bad)} has no exit when eps=0 (checked by construction)."
    )
