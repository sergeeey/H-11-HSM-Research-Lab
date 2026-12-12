"""Unit-level POMDP with noisy checks, observation cost, and effort cost (02.12.2026).

State of one unit: healthy (H) or damaged (D). Damage onset rate d (H -> D).
Controller acts without seeing the state. Actions:
  u in [0, 1]   repair effort: damaged units repaired at rate u; effort costs c*u per unit time
                (paid whether or not the unit is damaged: the controller does not know);
  lam >= 0      check rate: a check happens in a step with prob q = 1 - exp(-lam*Delta);
                check costs k*lam per unit time; outcome: positive with prob 1-p_fn if D,
                with prob p_fp if H.
Reward per unit time: P(H) - c*u - k*lam (net functional availability).
Belief b = P(D | history). Discount beta; value iteration on a belief grid; linear interpolation.

Benchmarks:
  * blind (no checks): best constant u, J_B = max_u [u/(u+d) - c u] (Section value_information.py);
  * full-information limit (p_fn = p_fp = 0, k = 0): the POMDP should approach the informed bound.

Run:  python pomdp_unit.py
"""

import numpy as np


def build_model(d, c, k, p_fn, p_fp, Delta, us, lams, grid):
    nb = len(grid)
    actions = [(u, lam) for u in us for lam in lams]
    na = len(actions)
    # precompute transitions: for each belief node i and action a, three outcome branches
    # with probabilities and interpolation indices/weights.
    idx = np.zeros((nb, na, 3, 2), dtype=int)
    wt = np.zeros((nb, na, 3, 2))
    pr = np.zeros((nb, na, 3))
    rew = np.zeros((nb, na))
    for i, b in enumerate(grid):
        for a, (u, lam) in enumerate(actions):
            p_u = 1 - np.exp(-u * Delta)
            p_d = 1 - np.exp(-d * Delta)
            bt = b * (1 - p_u) + (1 - b) * p_d  # predicted damage probability at end of step
            q = 1 - np.exp(-lam * Delta)
            Pplus = bt * (1 - p_fn) + (1 - bt) * p_fp
            b_pos = bt * (1 - p_fn) / Pplus if Pplus > 1e-15 else bt
            b_neg = bt * p_fn / (1 - Pplus) if (1 - Pplus) > 1e-15 else bt
            branches = [
                (q * Pplus, b_pos),
                (q * (1 - Pplus), b_neg),
                (1 - q, bt),
            ]
            for j, (pj, bj) in enumerate(branches):
                pr[i, a, j] = pj
                x = np.clip(bj, 0.0, 1.0) * (nb - 1)
                lo = int(np.floor(x))
                lo = min(lo, nb - 2)
                w = x - lo
                idx[i, a, j] = (lo, lo + 1)
                wt[i, a, j] = (1 - w, w)
            rew[i, a] = ((1 - b) - c * u - k * lam) * Delta
    return actions, pr, idx, wt, rew


def value_iteration(actions, pr, idx, wt, rew, beta, Delta, iters=20000, tol=1e-10):
    nb, na = rew.shape[0], rew.shape[1]
    gamma = np.exp(-beta * Delta)
    V = np.zeros(nb)
    for it in range(iters):
        EV = np.zeros((nb, na))
        for j in range(3):
            v_lo = V[idx[:, :, j, 0]]
            v_hi = V[idx[:, :, j, 1]]
            interp = wt[:, :, j, 0] * v_lo + wt[:, :, j, 1] * v_hi
            EV += pr[:, :, j] * interp
        Q = rew + gamma * EV
        Vn = Q.max(axis=1)
        if np.max(np.abs(Vn - V)) < tol:
            V = Vn
            break
        V = Vn
    policy = Q.argmax(axis=1)
    return V, policy, it


def average_from_value(V0, beta):
    return beta * V0


def simulate(actions, policy, grid, d, c, k, p_fn, p_fp, Delta, steps, seed=0):
    rng = np.random.default_rng(seed)
    state = 0  # 0 healthy, 1 damaged
    b = 0.0  # belief starts at healthy
    total_H = 0.0
    total_cost = 0.0
    for _ in range(steps):
        i = int(round(b * (len(grid) - 1)))
        u, lam = actions[policy[i]]
        # true dynamics over the step
        if state == 0:
            if rng.random() < 1 - np.exp(-d * Delta):
                state = 1
        else:
            if rng.random() < 1 - np.exp(-u * Delta):
                state = 0
        total_H += (state == 0) * Delta
        total_cost += (c * u + k * lam) * Delta
        # belief update (same model as in build_model)
        p_u = 1 - np.exp(-u * Delta)
        p_d = 1 - np.exp(-d * Delta)
        bt = b * (1 - p_u) + (1 - b) * p_d
        q = 1 - np.exp(-lam * Delta)
        if rng.random() < q:
            positive = rng.random() < ((1 - p_fn) if state == 1 else p_fp)
            Pplus = bt * (1 - p_fn) + (1 - bt) * p_fp
            if positive:
                b = bt * (1 - p_fn) / Pplus if Pplus > 1e-15 else bt
            else:
                b = bt * p_fn / (1 - Pplus) if (1 - Pplus) > 1e-15 else bt
        else:
            b = bt
    T = steps * Delta
    return total_H / T, total_cost / T


if __name__ == "__main__":
    d, c = 0.3, 0.3
    Delta = 0.2
    beta = 0.05
    us = [0.0, 0.25, 0.5, 0.75, 1.0]
    lams = [0.0, 1.0, 2.0, 4.0, 8.0]
    grid = np.linspace(0.0, 1.0, 101)

    configs = [
        ("full info, free checks (k=0, no noise)", 0.0, 0.0, 0.0),
        ("full info, check cost k=0.05", 0.05, 0.0, 0.0),
        ("noisy: p_fn=0.2, p_fp=0.05, k=0.05", 0.05, 0.2, 0.05),
        ("noisy: p_fn=0.2, p_fp=0.05, k=0", 0.0, 0.2, 0.05),
        ("no checks (blind only), lam=0 forced", 0.05, 0.0, 0.0),
    ]
    print("== unit POMDP: optimal average net availability (approx beta*V(healthy)) ==")
    for label, k, p_fn, p_fp in configs:
        if label.startswith("no checks"):
            acts_lams = [0.0]
        else:
            acts_lams = lams
        actions, pr, idx, wt, rew = build_model(d, c, k, p_fn, p_fp, Delta, us, acts_lams, grid)
        V, policy, it = value_iteration(actions, pr, idx, wt, rew, beta, Delta)
        J = average_from_value(V[0], beta)
        # policy summary: fraction of belief grid where some check is used, max effort used
        checks_used = sum(1 for a in policy if actions[a][1] > 0) / len(policy)
        effort_at_high_belief = actions[policy[-1]][0]
        sim_H, sim_cost = simulate(
            actions, policy, grid, d, c, k, p_fn, p_fp, Delta, 200000, seed=1
        )
        print(
            f"   {label:42s}: J_V={J:.4f} (iterations {it}); MC: availability={sim_H:.4f}, "
            f"cost={sim_cost:.4f}, net={sim_H - sim_cost:.4f}; checks used on {checks_used:.0%} of grid; "
            f"effort at b=1: {effort_at_high_belief}"
        )
    print(
        "\n   benchmark blind closed form: max_u [u/(u+d) - c u] = (1 - sqrt(c d))^2 =",
        f"{(1 - np.sqrt(c * d)) ** 2:.4f} (u* = {min(1.0, np.sqrt(d / c) - d):.2f})",
    )
    print(
        "   informed unlimited-effort limit (no noise, no check cost): 1 - c d =",
        f"{1 - c * d:.4f}",
    )
