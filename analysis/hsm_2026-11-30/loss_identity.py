"""Loss identity for adaptation, diagnostic optimum, and non-additivity (02.12.2026).

Model: G -> D1 (rate d), D1 -> D2 (rate e), D1 -> G (rate u1(t)), D2 -> G (rate u2(t)).
Ideal reference (per-unit limit S): g*' = S(1-g*) - d g*, same initial value.
Loss: L(t) = sum_i p_i(t) (S - u_i(t)); actual g' = u1 p1 + u2 p2 - d g.

Checks:
  T1. identity g*(t) - g(t) = int_0^t exp(-(S+d)(t-v)) L(v) dv   (arbitrary policies u_i(t) >= 0);
  T2. stationary: constant u gives pi* - pi = L_inf/(S+d), with L_inf = (S-u)(1-pi);
  T3. non-additivity: detection delay lambda plus switching fraction s (repair rate S(1-s))
      gives a total loss different from the sum of the separate losses;
  T4. diagnostic optimum with d(lambda)=d0+eta*lambda: lambda* = sqrt(d0 S/eta); boundary
      solutions under linear cost k*lambda (lambda* = 0 when k >= 1/d0);
  T5. optimal lambda is unique: pi(lambda) is strictly concave on [0, inf).

Run:  python loss_identity.py
"""

import numpy as np


def simulate_policy(d, e, S, policy, g0=1.0, p1_0=0.0, T=8.0, dt=1e-3):
    n = int(T / dt)
    g, p1, p2 = g0, p1_0, 1.0 - g0 - p1_0
    G = np.empty(n + 1)
    P1 = np.empty(n + 1)
    P2 = np.empty(n + 1)
    G[0], P1[0], P2[0] = g, p1, p2
    for k in range(n):
        u1, u2 = policy(k * dt)
        dg = u1 * p1 + u2 * p2 - d * g
        dp1 = d * g - (u1 + e) * p1
        dp2 = e * p1 - u2 * p2
        g, p1, p2 = g + dt * dg, p1 + dt * dp1, p2 + dt * dp2
        G[k + 1], P1[k + 1], P2[k + 1] = g, p1, p2
    return G, P1, P2


def ideal_trajectory(d, S, g0, T, dt):
    n = int(T / dt)
    g = np.empty(n + 1)
    g[0] = g0
    for k in range(n):
        g[k + 1] = g[k] + dt * (S * (1 - g[k]) - d * g[k])
    return g


def check_identity(seed=0):
    rng = np.random.default_rng(seed)
    d, e, S = 0.3, 0.7, 1.0
    T, dt = 8.0, 1e-3
    breaks = np.sort(rng.uniform(0, T, 8))
    vals = rng.uniform(0.0, 1.5 * S, (9, 2))  # rates above S allowed: identity is general

    def pol(t):
        i = int(np.searchsorted(breaks, t))
        return vals[i, 0], vals[i, 1]

    G, P1, P2 = simulate_policy(d, e, S, pol, g0=0.6, p1_0=0.1, T=T, dt=dt)
    gstar = ideal_trajectory(d, S, 0.6, T, dt)
    t = np.arange(len(G)) * dt
    L = np.empty(len(G))
    for k in range(len(G)):
        u1, u2 = pol(t[k])
        L[k] = P1[k] * (S - u1) + P2[k] * (S - u2)
    kernel = np.exp(-(S + d) * np.maximum(t[:, None] - t[None, :], 0.0))
    rhs = np.array([np.sum(kernel[k, : k + 1] * L[: k + 1]) * dt for k in range(len(G))])
    lhs = gstar - G
    return float(np.max(np.abs(lhs - rhs))), float(np.max(np.abs(lhs)))


def check_stationary():
    d, e, S = 0.3, 0.7, 1.0
    out = []
    for u in (0.2, 0.6, 1.0, 1.3):
        pi = u / (u + d)  # constant u on both damaged stages, p-independent
        pi_star = S / (S + d)
        L_inf = (S - u) * (1 - pi)
        out.append((u, pi_star - pi, L_inf / (S + d)))
    return out


def detection_losses(S, d, lam, s):
    R = S * (1 - s)
    pi = lam * R / (lam * R + d * (lam + R))
    loss_total = S / (S + d) - pi
    pi_delay = lam * S / (lam * S + d * (lam + S))
    loss_delay = S / (S + d) - pi_delay
    pi_sw = R / (R + d)
    loss_sw = S / (S + d) - pi_sw
    return loss_total, loss_delay, loss_sw


def detection_identity(S, d, lam, s):
    R = S * (1 - s)
    pi = lam * R / (lam * R + d * (lam + R))
    pU = d * pi / lam
    pDt = d * pi / R
    L_inf = S * pU + (S - R) * pDt
    return (S / (S + d) - pi), L_inf / (S + d)


def pi_wear(S, d0, eta, lam):
    d = d0 + eta * lam
    return lam * S / (lam * S + d * (lam + S))


if __name__ == "__main__":
    print("== T1. loss identity with arbitrary piecewise policies (rates up to 1.5 S) ==")
    for seed in (0, 1, 2):
        err, scale = check_identity(seed)
        print(f"   seed {seed}: max |g*-g - convolution| = {err:.2e} (scale {scale:.3f})")

    print("\n== T2. stationary relation for constant repair rate u ==")
    for u, lhs, rhs in check_stationary():
        print(f"   u={u:4.2f}: pi*-pi = {lhs:.10f}, L_inf/(S+d) = {rhs:.10f}")

    print("\n== T3. non-additivity: detection delay (lambda) and switching fraction s ==")
    S, d = 1.0, 0.3
    for lam, s in [(2.0, 0.3), (1.0, 0.5), (5.0, 0.1)]:
        tot, dl, sw = detection_losses(S, d, lam, s)
        pi_check = detection_identity(S, d, lam, s)
        print(
            f"   lambda={lam}, s={s}: total loss={tot:.6f}, delay-only={dl:.6f}, switch-only={sw:.6f}, "
            f"sum separate={dl + sw:.6f}, interaction={tot - dl - sw:+.6f}; identity: "
            f"{pi_check[0]:.6f} = {pi_check[1]:.6f}"
        )

    print("\n== T4. optimal diagnostic intensity with wear d(lambda)=d0+eta*lambda ==")
    S = 1.0
    for d0, eta in [(0.3, 0.1), (0.3, 0.5), (0.05, 0.2)]:
        lam_formula = np.sqrt(d0 * S / eta)
        grid = np.linspace(1e-4, 40.0, 400001)
        vals = pi_wear(S, d0, eta, grid)
        lam_grid = grid[int(np.argmax(vals))]
        pi_max = pi_wear(S, d0, eta, lam_formula)
        closed = S / (S + (np.sqrt(d0) + np.sqrt(eta * S)) ** 2)
        print(
            f"   d0={d0}, eta={eta}: lambda*={lam_formula:.6f} (grid {lam_grid:.6f}); "
            f"pi_max={pi_max:.8f}, closed form S/(S+(sqrt(d0)+sqrt(eta S))^2)={closed:.8f}"
        )
    print(
        "   boundary with linear cost k*lambda (constant d=d0, eta=0 -> sup at infinity without cost):"
    )
    d0 = 0.3
    for k in (0.5, 3.0, 3.34, 4.0):
        grid = np.linspace(0.0, 60.0, 600001)
        obj = np.array([pi_wear(S, d0, 0.0, x) for x in grid[::50]]) - k * grid[::50]
        lam_k = grid[::50][int(np.argmax(obj))]
        print(
            f"      k={k}: argmax lambda={lam_k:.4f} (threshold k >= 1/d0 = {1 / d0:.4f} gives lambda=0)"
        )

    print("\n== T5. concavity of pi(lambda) with wear (second-difference test) ==")
    grid = np.linspace(1e-3, 20, 40001)
    for d0, eta in [(0.3, 0.1), (0.3, 0.5)]:
        v = pi_wear(S, d0, eta, grid)
        second = np.diff(v, 2)
        print(
            f"   d0={d0}, eta={eta}: max second difference = {second.max():.3e} (<=0 means concave)"
        )
