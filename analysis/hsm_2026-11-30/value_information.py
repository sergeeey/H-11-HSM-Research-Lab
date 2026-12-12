"""Value of information in repair: blind universal repair vs informed repair (02.12.2026).

Two architectures, same per-unit degradation d, repair effort cost c per unit of repair activity.

  BLIND (universal, no state knowledge): repair rate u applied to every unit, healthy or not.
      Effect: damaged units repaired at rate u. Effort cost: c*u per unit time (all units).
      pi_B = u/(u+d);  J_B(u) = pi_B - c u;  optimum u* = sqrt(d/c) - d (if > 0),
      J_B* = (1 - sqrt(c d))^2.

  INFORMED (damage detection at rate lambda, repair rate v after detection, unlimited v):
      pi(lambda, v) = lambda v / (lambda v + d (lambda + v)).
      Effort cost = c v p_Dt with p_Dt = d pi / v, i.e. c d pi (independent of v).
      Detection cost k*lambda. J_I(lambda, v) = (1 - c d) pi - k lambda.
      v -> infinity: pi -> lambda/(lambda + d).
      Optimum over lambda: lambda* = sqrt((1 - c d) d / k) - d (if > 0).

  Gross value of information (no detection cost, k = 0, unlimited v):
      V = (1 - c d) - (1 - sqrt(c d))^2 = 2 sqrt(c d) (1 - sqrt(c d)),  maximal 1/2 at c d = 1/4.

Run:  python value_information.py
"""

import numpy as np


def pi_informed(lam, v, d):
    return lam * v / (lam * v + d * (lam + v))


def J_blind(u, c, d):
    return u / (u + d) - c * u


def J_informed(lam, v, c, d, k):
    return (1 - c * d) * pi_informed(lam, v, d) - k * lam


if __name__ == "__main__":
    d = 0.3
    print("== blind universal repair: closed form vs grid ==")
    for c in (0.05, 0.3, 0.6):
        u_star = np.sqrt(d / c) - d
        grid = np.linspace(1e-4, 10, 200001)
        vals = J_blind(grid, c, d)
        u_num = grid[int(np.argmax(vals))]
        J_closed = (1 - np.sqrt(c * d)) ** 2
        print(
            f"   c={c}: u*={u_star:.6f} (grid {u_num:.6f}), J_B*={J_closed:.6f} "
            f"(grid {vals.max():.6f})"
        )

    print("\n== informed repair: effort cost identity c*v*p_Dt = c*d*pi (chain check) ==")
    for lam, v in [(0.5, 1.0), (2.0, 0.5), (3.0, 4.0)]:
        pi = pi_informed(lam, v, d)
        p_U = d * pi / lam
        p_Dt = d * pi / v
        # stationary check for the chain G -> U (d), U -> Dt (lambda), Dt -> G (v)
        Q = np.array([[-d, d, 0.0], [0.0, -lam, lam], [v, 0.0, -v]])
        A = np.vstack([Q.T, np.ones(3)])
        b = np.array([0, 0, 0, 1.0])
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        print(
            f"   lambda={lam}, v={v}: pi={pi:.6f} (chain {sol[0]:.6f}); "
            f"effort c*v*p_Dt={v * p_Dt:.6f} vs d*pi={d * pi:.6f}"
        )

    print(
        "\n== gross value of information V(c) = 2 sqrt(cd)(1-sqrt(cd)) vs blind/informed optimum =="
    )
    for c in (0.05, 0.1, 0.3, 0.6, 0.8):
        x = np.sqrt(c * d)
        V_formula = 2 * x * (1 - x)
        J_inf_sup = 1 - c * d  # v -> infinity, lambda -> infinity
        J_blind_opt = (1 - x) ** 2
        print(
            f"   c={c}: V={V_formula:.6f}; informed sup={J_inf_sup:.6f} - blind opt={J_blind_opt:.6f}"
            f" = {J_inf_sup - J_blind_opt:.6f}"
        )

    print("\n== informed with detection cost k: optimal lambda and value vs blind ==")
    for c, k in [(0.3, 0.02), (0.3, 0.1), (0.1, 0.05)]:
        lam_star = np.sqrt((1 - c * d) * d / k) - d
        grid = np.linspace(1e-4, 20, 200001)
        vals = np.array(
            [(1 - c * d) * grid[i] / (grid[i] + d) - k * grid[i] for i in range(0, len(grid), 10)]
        )
        lam_num = grid[::10][int(np.argmax(vals))]
        J_inf = (
            (1 - c * d) * lam_star / (lam_star + d) - k * lam_star if lam_star > 0 else float("nan")
        )
        u = np.sqrt(d / c) - d
        J_b = J_blind(u, c, d)
        print(
            f"   c={c}, k={k}: lambda*={lam_star:.5f} (grid {lam_num:.5f}), J_I={J_inf:.5f}, "
            f"J_B={J_b:.5f}, gain of information = {J_inf - J_b:+.5f}"
        )
