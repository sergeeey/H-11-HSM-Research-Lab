"""Resource models, information cost, and degrading adaptation (02.12.2026).

  R1. Closed form g(t) for the adaptive per-unit model (g0 = 1, correct initial state).
  R2. Absolute-capacity model: repairs per unit time are capped by absolute capacity S,
      and each damaged unit is repaired at most at per-unit rate r:
          g' = min(S, r(1-g)) - d g.
      Equilibrium: g* = S/d if S/d <= 1 - S/r;  otherwise g* = r/(r+d).
      The per-unit model (r = S) gives S/(S+d); the answer depends on the resource model.
  R3. Detection with rate lambda (undetected damage -> detected at rate lambda -> repaired at rate S):
          pi(lambda) = lambda S / (lambda S + d (lambda + S)),  fraction of adaptive value:
          f(lambda) = lambda (S+d) / (lambda (S+d) + d S).
      Minimal detection rate for fraction >= 1-eps: lambda_eps = d S (1-eps) / (eps (S+d)).
      Optimal rate with linear cost k*lambda (constant d): lambda* = (S sqrt(d/k) - d S)/(S+d).
      With diagnostic wear d(lambda) = d0 + eta lambda: interior optimum (checked numerically).
  R4. Degrading mechanism: sensors fail at rate phi and recover at rate rho. Availability
      with a sensor that can be permanently lost (rho = 0) tends to zero; with rho > 0 it is positive.

Run:  python adaptive_resources.py
"""

import numpy as np

from continuous_check import stationary


def adaptive_closed_form(S, d, t, g0=1.0):
    pi = S / (S + d)
    return pi + (g0 - pi) * np.exp(-(S + d) * t)


def absolute_capacity_equilibrium(S, d, r):
    if S / d <= 1.0 - S / r:
        return S / d
    return r / (r + d)


def simulate_absolute(S, d, r, g0=1.0, T=60.0, dt=1e-3):
    g = g0
    for _ in range(int(T / dt)):
        g += dt * (min(S, r * (1 - g)) - d * g)
    return g


def detection_pi(S, d, lam):
    return lam * S / (lam * S + d * (lam + S))


def detection_fraction(S, d, lam):
    return lam * (S + d) / (lam * (S + d) + d * S)


def detection_pi_wear(S, d0, eta, lam):
    d = d0 + eta * lam
    return lam * S / (lam * S + d * (lam + S))


def sensor_chain(d, S, lam, phi, rho):
    """States: 0 Gk (healthy, sensor ok), 1 Gf (healthy, sensor failed), 2 Uk (damaged, sensor ok),
    3 Uf (damaged, sensor failed), 4 Dt (detected, under repair)."""
    Q = np.zeros((5, 5))
    Q[0, 2] = d
    Q[0, 1] = phi
    Q[1, 3] = d
    Q[1, 0] = rho
    Q[2, 4] = lam
    Q[2, 3] = phi
    Q[3, 2] = rho
    Q[4, 0] = S
    for i in range(5):
        Q[i, i] = -Q[i].sum()
    return Q


def sensor_availability_at(Q, t, dt=1e-2):
    p = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    n = int(t / dt)
    for _ in range(n):
        p = p + dt * (p @ Q)
    return p[0] + p[1]


if __name__ == "__main__":
    d, S = 0.3, 1.0

    print("== R1. closed form g(t) vs exact linear dynamics (g0=1, lumped adaptive chain) ==")
    Q = np.array([[-d, d, 0.0], [S, -(S + 1.0), 1.0], [S, 0.0, -S]])
    ev, V = np.linalg.eig(Q)
    p0 = np.array([1.0, 0.0, 0.0])
    worst = 0.0
    for t in (0.5, 1.0, 2.0, 5.0, 10.0):
        pt = (V @ np.diag(np.exp(ev * t)) @ np.linalg.inv(V)).T @ p0
        worst = max(worst, abs(pt[0].real - adaptive_closed_form(S, d, t)))
    print(f"   max |exact - closed form| over t: {worst:.2e}")

    print("\n== R2. absolute capacity S with per-unit cap r: equilibrium vs closed form ==")
    for S2, d2, r in [(0.2, 0.3, 2.0), (0.5, 0.3, 2.0), (0.25, 0.3, 1.0), (0.25, 0.3, 0.25)]:
        g_num = simulate_absolute(S2, d2, r)
        g_pred = absolute_capacity_equilibrium(S2, d2, r)
        per_unit = S2 / (S2 + d2)
        print(
            f"   S={S2} d={d2} r={r}: simulated g*={g_num:.4f}, predicted {g_pred:.4f}, "
            f"per-unit model S/(S+d)={per_unit:.4f}"
        )

    print("\n== R3. detection model: closed form vs stationary chain, and optimal rate ==")
    for lam in (0.5, 2.0, 10.0):
        Qd = np.array([[-d, d, 0.0], [0.0, -lam, lam], [S, 0.0, -S]])
        pi_num = stationary(Qd)[0]
        print(
            f"   lambda={lam:5.2f}: numeric pi_G={pi_num:.8f}, closed form={detection_pi(S, d, lam):.8f}, "
            f"fraction of adaptive={detection_fraction(S, d, lam):.4f}"
        )
    for eps in (0.2, 0.1, 0.05):
        lam_e = d * S * (1 - eps) / (eps * (S + d))
        print(
            f"   minimal lambda for fraction >= {1 - eps:.2f}: lambda_eps = {lam_e:.4f} "
            f"(check f = {detection_fraction(S, d, lam_e):.4f})"
        )
    for k in (0.02, 0.05, 0.1):
        lam_star = (S * np.sqrt(d / k) - d * S) / (S + d)
        grid = np.linspace(1e-3, 50, 200001)
        val = np.array([detection_pi(S, d, x) - k * x for x in grid[::20]])
        lam_num = grid[::20][int(np.argmax(val))]
        print(f"   cost k={k}: closed-form lambda*={lam_star:.4f}, grid argmax={lam_num:.4f}")
    print("   diagnostic wear d(lambda)=d0+eta*lambda (cost-free detection):")
    for d0, eta in [(0.3, 0.0), (0.3, 0.1), (0.3, 0.5)]:
        grid = np.linspace(1e-3, 50, 20001)
        vals = np.array([detection_pi_wear(S, d0, eta, x) for x in grid])
        print(
            f"      d0={d0}, eta={eta}: argmax pi(lambda)={grid[int(np.argmax(vals))]:.3f}, "
            f"max pi={vals.max():.5f}, lambda->inf limit={S / (S + eta):.5f}"
        )

    print("\n== R4. sensor loss: availability with and without sensor recovery ==")
    lam = 2.0
    for phi, rho in [(0.1, 0.5), (0.1, 0.05), (0.1, 0.0)]:
        Qs = sensor_chain(d, S, lam, phi, rho)
        if rho > 0:
            pis = stationary(Qs)
            print(f"   phi={phi}, rho={rho}: stationary availability = {pis[0] + pis[1]:.5f}")
        else:
            for t in (20.0, 50.0, 100.0):
                print(
                    f"   phi={phi}, rho=0 (no sensor recovery): availability at t={t:5.1f} = "
                    f"{sensor_availability_at(Qs, t):.5f}"
                )
