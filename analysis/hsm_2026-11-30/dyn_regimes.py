"""Joint asymptotics of the threshold and the relaxation time (02.12.2026).

Hypothesis under test (H1): stationary law p*(T) ~ C T^(-1/rho) and relaxation tau(p) ~ A p^(-gamma).
Then tau(p*)/T ~ A C^(-gamma) T^(gamma/rho - 1): stationary regime iff gamma/rho < 1.

Graphs (L0: descriptive, computed model):
  chain2  : k=2 damage chain, rho=2 (known stationary law)
  trap220 : 5-state graph from traps_violation_long.py, rho=1, known exponent ~2 (violation)
  two_trap: symmetric two-trap graph, rho=1 (law holds)
For each: rho (tree formula), stationary fit of pi_G, gamma from tau(p) over p in [1e-5, 1e-3],
threshold p*(T) for T in 400..6400, tau(p*(T))/T and its exponent, and the linearised threshold
p_lin(T) = -F(T;0)/(dF/dp)(T;0) for comparison.
"""

import numpy as np

import traps_random as R
from structural_exponent import min_repair_trees

GRAPHS = {
    "chain1": (2, [(0, 1, "n"), (0, 1, "d"), (1, 0, "r")]),
    "chain2": (3, [(0, 1, "n"), (0, 1, "d"), (1, 2, "n"), (2, 1, "r"), (1, 0, "r")]),
    "chain3": (
        4,
        [(0, 1, "n"), (0, 1, "d"), (1, 2, "n"), (2, 3, "n"), (3, 2, "r"), (2, 1, "r"), (1, 0, "r")],
    ),
    "trap220": (
        5,
        [
            (4, 0, "r"),
            (2, 0, "r"),
            (1, 2, "r"),
            (3, 2, "r"),
            (1, 0, "r"),
            (0, 4, "r"),
            (0, 3, "n"),
            (2, 1, "n"),
        ],
    ),
    "two_trap": (
        3,
        [
            (0, 1, "n"),
            (0, 2, "n"),
            (0, 1, "d"),
            (0, 2, "d"),
            (1, 0, "r"),
            (2, 0, "r"),
            (1, 2, "r"),
            (2, 1, "r"),
        ],
    ),
}
TS = [400, 1600, 6400]


def rho_of(n, edges):
    te = [(i, j, "r" if t == "r" else "n") for (i, j, t) in edges]
    e = {r: min_repair_trees(n, te, r) for r in range(n)}
    ev = {r: v for r, v in e.items() if v is not None}
    return ev[0] - min(ev.values())


def tau_of(n, edges, p):
    P = R.build(n, edges, p, True)
    w = sorted(np.abs(np.linalg.eigvals(P)), reverse=True)
    return 1.0 / max(1 - w[1], 1e-15)


def pi_G(n, edges, p):
    P = R.build(n, edges, p, True)
    w, v = np.linalg.eig(P.T)
    i = np.argmin(np.abs(w - 1))
    pi = np.real(v[:, i])
    return pi[0] / pi.sum()


def fit_slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


for name, (n, edges) in GRAPHS.items():
    rho = rho_of(n, edges)
    ps = np.logspace(-5, -3, 9)
    gamma = -fit_slope(ps, [tau_of(n, edges, p) for p in ps])
    pis = np.logspace(-5, -3, 9)
    stat_exp = fit_slope(pis, [pi_G(n, edges, p) for p in pis])
    thr = [R.threshold(n, edges, T) for T in TS]
    print(
        f"== {name}: rho={rho}, gamma={gamma:.3f} (tau~p^-gamma), stationary exponent of pi_G={stat_exp:.3f}"
    )
    if any(t is None for t in thr):
        print("   threshold missing for some T:", thr)
        continue
    ratio = [tau_of(n, edges, p) / T for p, T in zip(thr, TS)]
    print("   p*(T) =", [float(f"{t:.4g}") for t in thr])
    print("   tau(p*)/T =", [round(r, 4) for r in ratio])
    lx = np.log(np.array(TS, float))
    print(
        f"   exponent of p*(T): {-np.polyfit(lx, np.log(thr), 1)[0]:.3f}  (stationary prediction 1/rho = {1 / rho:.3f})"
    )
    print(
        f"   exponent of tau(p*)/T in T: {np.polyfit(lx, np.log(ratio), 1)[0]:.3f}  (H1 prediction gamma/rho - 1 = {gamma / rho - 1:.3f})"
    )
    # linearised threshold at p=0 (transient regime): p_lin = -F(T,0)/F'(T,0)
    h = 1e-7
    plin = []
    for T in TS:
        F0 = R.F(n, edges, 0.0, T)
        dF = (R.F(n, edges, h, T) - R.F(n, edges, 0.0, T)) / h
        plin.append(-F0 / dF if dF != 0 else float("nan"))
    print(
        "   linearised p_lin(T) =",
        [float(f"{x:.4g}") for x in plin],
        " (exponent",
        round(-np.polyfit(lx, np.log(np.abs(plin)), 1)[0], 3),
        ")",
    )
