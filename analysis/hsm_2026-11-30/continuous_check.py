"""Independent check of the continuous three-state model (02.12.2026).

Model (generator Q, rows = from, columns = to, order G, D1, D2):
    G->D1: d,   D1->D2: e,   D1->G: r1,   D2->G: r2,   r1 + r2 = S.

Checks:
  1. stationary pi_G equals the closed form (r1+e) r2 / [(r1+e) r2 + d (r2+e)];
  2. argmax over r2 of pi_G equals r2* = min{S, sqrt(e(S+2e)) - e} (grid search);
  3. boundary: argmax reaches the corner r2 = S exactly when e/S >= (1+sqrt5)/2;
  4. relaxation rate gamma(r2) (smallest nonzero |eigenvalue|) has argmax at min{S,(S+d)/2};
  5. the discrete-time analogue (per-step probabilities) and a 4-state chain: is the threshold golden?

Run:  python continuous_check.py
"""

import numpy as np

PHI = (1 + np.sqrt(5)) / 2


def generator(d, e, r1, r2):
    return np.array(
        [
            [-d, d, 0.0],
            [r1, -(r1 + e), e],
            [r2, 0.0, -r2],
        ]
    )


def stationary(Q):
    n = Q.shape[0]
    A = np.vstack([Q.T, np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    pi, *_ = np.linalg.lstsq(A, b, rcond=None)
    return pi


def piG_formula(d, e, S, r2):
    r1 = S - r2
    return (r1 + e) * r2 / ((r1 + e) * r2 + d * (r2 + e))


def r2_star(e, S):
    return min(S, np.sqrt(e * (S + 2 * e)) - e)


def grid_argmax(fn, S, n=20001):
    xs = np.linspace(S / n, S, n)  # r2 in (0, S]
    vals = np.array([fn(x) for x in xs])
    return xs[int(np.argmax(vals))], vals.max()


def relaxation_rate(d, e, S, r2):
    Q = generator(d, e, S - r2, r2)
    ev = np.linalg.eigvals(Q)
    mags = sorted(abs(ev.real[np.abs(ev) > 1e-12]))
    return mags[0]


def discrete_piG(d, e, r1, r2):
    P = np.array(
        [
            [1 - d, d, 0.0],
            [r1, 1 - r1 - e, e],
            [r2, 0.0, 1 - r2],
        ]
    )
    return stationary(P - np.eye(3))[0]


if __name__ == "__main__":
    rng = np.random.default_rng(1)

    print("== 1. closed form for pi_G (continuous) ==")
    worst = 0.0
    for _ in range(200):
        d, e, S = rng.uniform(0.05, 2, 3)
        r2 = rng.uniform(0.01, S - 0.01)
        Q = generator(d, e, S - r2, r2)
        worst = max(worst, abs(stationary(Q)[0] - piG_formula(d, e, S, r2)))
    print(f"   max |numeric - formula| over 200 random points: {worst:.2e}")

    print("\n== 2. argmax r2 of pi_G vs closed form r2* ==")
    worst = 0.0
    for _ in range(40):
        d, e, S = rng.uniform(0.05, 2, 3)
        arg, _ = grid_argmax(lambda x: piG_formula(d, e, S, x), S)
        worst = max(worst, abs(arg - r2_star(e, S)))
    print(f"   max |grid argmax - r2*| over 40 random points: {worst:.2e}")
    print("   note: r2* does not depend on d (d cancels in the optimization).")

    print("\n== 3. boundary e/S = phi (golden ratio) for full deep concentration ==")
    for ratio in (1.5, 1.6, PHI - 0.02, PHI, PHI + 0.02, 1.8, 2.5):
        d, S = 0.3, 1.0
        e = ratio * S
        arg, _ = grid_argmax(lambda x: piG_formula(d, e, S, x), S)
        print(f"   e/S={ratio:.4f}: argmax r2={arg:.4f}  corner(r2=S)={abs(arg - S) < 1e-3}")

    print("\n== 4. relaxation rate: argmax r2 vs min{S,(S+d)/2} ==")
    for d, e, S in [(0.3, 1.0, 1.0), (1.5, 1.0, 1.0), (0.2, 0.2, 1.0), (0.8, 2.0, 1.0)]:
        arg, _ = grid_argmax(lambda x: relaxation_rate(d, e, S, x), S, n=2001)
        pred = min(S, (S + d) / 2)
        print(
            f"   d={d} e={e} S={S}: argmax gamma r2={arg:.4f}, predicted {pred:.4f}, "
            f"availability optimum r2*={r2_star(e, S):.4f}"
        )

    print("\n== 5a. discrete-time analogue: threshold e/S at which argmax reaches r2=S ==")
    # per-step probabilities must satisfy r1 + e <= 1 and d <= 1: restrict e <= 1 - S
    for d, S in [(0.1, 0.3), (0.3, 0.3), (0.05, 0.2)]:
        lo, hi = 0.05 * S, 1.0 - S
        arg_hi, _ = grid_argmax(lambda x: discrete_piG(d, hi, S - x, x), S, n=2001)
        if abs(arg_hi - S) > 2e-3:
            print(f"   d={d} S={S}: argmax never reaches corner for e<=1-S (argmax={arg_hi:.4f})")
            continue
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            arg, _ = grid_argmax(lambda x: discrete_piG(d, mid, S - x, x), S, n=2001)
            if abs(arg - S) < 2e-3:
                hi = mid
            else:
                lo = mid
        print(f"   d={d} S={S}: discrete threshold e/S = {hi / S:.5f} (continuous: {PHI:.5f})")
