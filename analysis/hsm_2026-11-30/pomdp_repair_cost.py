"""Alternative repair rule: repair is an optional action taken after an alarm, with cost c per attempt.
Checks whether the non-monotonicity of the optimal value in the false-alarm rate f survives.
c = 0 must reproduce the automatic-repair model of pomdp_diag.py (repair always taken after alarm).
Model: as in pomdp_diag.py; after alarm (y=1) the controller chooses repair (cost c, B->G w.p. r) or not.
"""

import numpy as np

GRID = np.linspace(0.0, 1.0, 4001)


def V_step(V, b, d, q, a, f, r, c):
    bmid = b * (1 - d)
    # y = 0 branch (no repair possible)
    pG0 = bmid * (1 - q) * (1 - f)
    pB0 = (1 - bmid * (1 - q)) * (1 - a)
    tot0 = pG0 + pB0
    bn0 = np.where(tot0 > 0, pG0 / np.where(tot0 > 0, tot0, 1), 0.0)
    rew0 = pG0
    cont0 = tot0 * np.interp(bn0, GRID, V)
    # y = 1 branch: choose repair or not
    pG1 = bmid * (1 - q) * f
    pB1 = (1 - bmid * (1 - q)) * a
    tot1 = pG1 + pB1
    safe = np.where(tot1 > 0, tot1, 1)
    bnN = np.where(tot1 > 0, pG1 / safe, 0.0)
    valN = pG1 + tot1 * np.interp(bnN, GRID, V)
    endR = pG1 + r * pB1
    bnR = np.where(tot1 > 0, endR / safe, 0.0)
    valR = endR - c * tot1 + tot1 * np.interp(bnR, GRID, V)
    val1 = np.maximum(valN, valR)
    # u = 1 total
    v1 = rew0 + cont0 + val1
    # u = 0 total
    bmid0 = b * (1 - d)
    v0 = bmid0 + np.interp(bmid0, GRID, V)
    return np.maximum(v0, v1)


def V_opt(T, d, q, a, f, r, c):
    V = np.zeros_like(GRID)
    for _ in range(T):
        V = V_step(V, GRID, d, q, a, f, r, c)
    return float(np.interp(1.0, GRID, V))


if __name__ == "__main__":
    d, q, r, a = 0.1, 0.2, 0.8, 0.5
    print(
        "c=0 reproduces automatic repair (T=10, a=0.5): ",
        [round(V_opt(10, d, q, a, f, r, 0.0), 6) for f in (0.0, 0.2, 0.5)],
        "(expect 7.42415, 7.43641, 7.50793 on 4001 grid, approx)",
    )
    for c in (0.0, 0.05, 0.2, 0.5):
        row = [(f, round(V_opt(10, d, q, a, f, r, c), 6)) for f in (0.0, 0.05, 0.2, 0.5)]
        mono = all(row[i + 1][1] >= row[i][1] - 1e-9 for i in range(len(row) - 1))
        print(f"c={c}: T=10 optimal value by f: {row}; nondecreasing in f: {mono}")
