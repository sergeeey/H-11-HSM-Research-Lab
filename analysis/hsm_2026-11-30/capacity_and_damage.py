"""Bounded repair capacity and repeated damage for the two-layer AND-OR model (03.12.2026).

Model (from and_or_recovery.py): damaged i is repaired in a step iff it has a functional R-in
neighbour AND a functional D-in neighbour. A dead state is one containing a nonempty trap
(irreversible loss of that part of the organization; V is always a trap, so total loss is death).

Parts:
  (1) exact minimal recovery time tau*(U, b) with at most b repairs per step, no new damage (BFS
      over damage sets). Checks tau* >= ceil(|U|/b) and tau* = n-1 for b = 1, U = V\\{x}.
  (2) repeated damage: each functional component fails independently with prob p per step;
      repair in each step: a uniformly random subset of size min(b, |available|).
      Exact Markov chain on 2^n damage sets. Lifetime E[T] from the fully healthy state,
      survival S_t, and the conditional theorem:
         if P(death within L steps | x) >= q for every living x, then
         P(T > kL | x) <= (1-q)^k and E[T | x] <= L/q.

Run:  python capacity_and_damage.py
"""

import itertools
import random
from collections import deque

import numpy as np

from and_or_recovery import in_masks, is_trap


def available(D, Rm, Dm, n):
    """Damaged nodes that have a functional R-in AND a functional D-in neighbour."""
    out = []
    for i in range(n):
        if (D >> i) & 1:
            if (Rm[i] & ~D) != 0 and (Dm[i] & ~D) != 0:
                out.append(i)
    return out


def min_time_capacity(U, Rm, Dm, n, b):
    """Exact minimum number of steps to reach D = 0 from D = U, with <= b repairs per step."""
    dist = {U: 0}
    q = deque([U])
    while q:
        D = q.popleft()
        if D == 0:
            return dist[D]
        av = available(D, Rm, Dm, n)
        if not av:
            continue
        for size in range(1, min(b, len(av)) + 1):
            for S in itertools.combinations(av, size):
                mask = 0
                for i in S:
                    mask |= 1 << i
                D2 = D & ~mask
                if D2 not in dist:
                    dist[D2] = dist[D] + 1
                    q.append(D2)
    return None


def traps_all(Rm, Dm, n):
    return [T for T in range(1, 1 << n) if is_trap(T, Rm, Dm, n)]


def lower_bound_check(n, families, b_values, rng, trials=300):
    """(1) tau*(U) >= ceil(|U|/b) for random recoverable U; equality statistics."""
    worst = {}
    for b in b_values:
        viol = 0
        tight = 0
        total = 0
        for _ in range(trials):
            arcs_R = [(j, i) for i in range(n) for j in range(n) if i != j and rng.random() < 0.4]
            arcs_D = [(j, i) for i in range(n) for j in range(n) if i != j and rng.random() < 0.4]
            Rm = in_masks(arcs_R, n)
            Dm = in_masks(arcs_D, n)
            traps = traps_all(Rm, Dm, n)
            U = rng.randrange(1, 1 << n)
            if U == (1 << n) - 1:
                continue
            if any((T & ~U) == 0 for T in traps):
                continue  # unrecoverable: not in scope of the bound
            tau = min_time_capacity(U, Rm, Dm, n, b)
            if tau is None:
                continue
            total += 1
            size = bin(U).count("1")
            lb = -(-size // b)
            if tau < lb:
                viol += 1
            if tau == lb:
                tight += 1
        worst[b] = (total, viol, tight)
    return worst


def check_b1_claim(n, rng, trials=400):
    """For b = 1: from U = V\\{x} (single functional x), if recoverable then tau* = n-1.

    Also test the general statement: any recoverable U gets full recovery in exactly |U| steps
    under b = 1 (each step has an available repair, since a damaged set with no available repair
    is a trap; a trap inside U would make U unrecoverable)."""
    ok_single = 0
    tot_single = 0
    ok_general = 0
    tot_general = 0
    for _ in range(trials):
        arcs_R = [(j, i) for i in range(n) for j in range(n) if i != j and rng.random() < 0.45]
        arcs_D = [(j, i) for i in range(n) for j in range(n) if i != j and rng.random() < 0.45]
        Rm = in_masks(arcs_R, n)
        Dm = in_masks(arcs_D, n)
        traps = traps_all(Rm, Dm, n)
        for x in range(n):
            U = ((1 << n) - 1) & ~(1 << x)
            if any((T & ~U) == 0 for T in traps):
                continue
            tot_single += 1
            tau = min_time_capacity(U, Rm, Dm, n, 1)
            if tau == n - 1:
                ok_single += 1
        U = rng.randrange(1, (1 << n) - 1)
        if not any((T & ~U) == 0 for T in traps):
            tot_general += 1
            tau = min_time_capacity(U, Rm, Dm, n, 1)
            if tau == bin(U).count("1"):
                ok_general += 1
    return (tot_single, ok_single), (tot_general, ok_general)


# --- repeated damage -------------------------------------------------------------------------


def dead_mask_fn(traps):
    def dead(D):
        for T in traps:
            if (T & ~D) == 0:
                return True
        return False

    return dead


def transition_matrix(Rm, Dm, n, p, b, traps):
    """States 0..2^n-1 (damage sets) plus absorbing 'dead' state index 2^n."""
    N = 1 << n
    DEAD = N
    P = np.zeros((N + 1, N + 1))
    dead = dead_mask_fn(traps)
    P[DEAD, DEAD] = 1.0
    for D in range(N):
        if dead(D):
            P[D, DEAD] = 1.0
            continue
        av = available(D, Rm, Dm, n)
        m = min(b, len(av))
        repair_outcomes = []
        if m == 0:
            repair_outcomes = [(D, 1.0)]
        else:
            subsets = list(itertools.combinations(av, m))
            w = 1.0 / len(subsets)
            for S in subsets:
                mask = 0
                for i in S:
                    mask |= 1 << i
                repair_outcomes.append((D & ~mask, w))
        for D1, w1 in repair_outcomes:
            functional = [i for i in range(n) if not (D1 >> i) & 1]
            f = len(functional)
            for r in range(f + 1):
                for failing in itertools.combinations(functional, r):
                    fm = 0
                    for i in failing:
                        fm |= 1 << i
                    pr = (p**r) * ((1 - p) ** (f - r))
                    if pr == 0.0:
                        continue
                    D2 = D1 | fm
                    target = DEAD if dead(D2) else D2
                    P[D, target] += w1 * pr
    return P


def lifetime_and_survival(P, n, L_list=(), K=6):
    N = 1 << n
    DEAD = N
    living = [s for s in range(N) if P[s, DEAD] < 1.0 - 1e-15]
    idx = {s: k for k, s in enumerate(living)}
    Q = np.zeros((len(living), len(living)))
    for s in living:
        for t in living:
            Q[idx[s], idx[t]] = P[s, t]
    h = np.linalg.solve(np.eye(len(living)) - Q, np.ones(len(living)))
    ET = {s: float(h[idx[s]]) for s in living}
    out = {"ET": ET, "living": living}
    if L_list:
        out["conditional"] = {}
        for L in L_list:
            PL = np.linalg.matrix_power(P, L)
            surv_L = {s: 1.0 - PL[s, DEAD] for s in living}
            q = min(1.0 - surv_L[s] for s in living)
            # conditional theorem checks
            surv_kL_all = []
            ok_surv = True
            PkL = np.eye(P.shape[0])
            for k in range(1, K + 1):
                PkL = PkL @ PL
                for s in living:
                    sk = 1.0 - PkL[s, DEAD]
                    if sk > (1 - q) ** k + 1e-12:
                        ok_surv = False
                surv_kL_all.append(max(1.0 - PkL[s, DEAD] for s in living))
            ok_ET = all(ET[s] <= (L / q if q > 0 else float("inf")) + 1e-9 for s in living)
            out["conditional"][L] = {
                "q": q,
                "ok_surv_bound": ok_surv,
                "ok_ET_bound": ok_ET,
                "min_ET_over_bound": None,
            }
    return out


def families(n):
    """Named two-layer configurations (R, D arc lists) on n vertices."""
    cyc = [(j, (j + 1) % n) for j in range(n)]
    star = [(0, i) for i in range(1, n)] + [(i, 0) for i in range(1, n)]
    comp = [(j, i) for i in range(n) for j in range(n) if i != j]
    return {
        "ring R=D": (cyc, cyc),
        "bidirected star R=D": (star, star),
        "complete R=D": (comp, comp),
        "ring R, complete D": (cyc, comp),
    }


def run_markov(n, p, b, L_list=(2, 4)):
    res = {}
    for name, (aR, aD) in families(n).items():
        Rm = in_masks(aR, n)
        Dm = in_masks(aD, n)
        traps = traps_all(Rm, Dm, n)
        P = transition_matrix(Rm, Dm, n, p, b, traps)
        out = lifetime_and_survival(P, n, L_list=L_list)
        res[name] = (out["ET"][0], out["conditional"] if "conditional" in out else None)
    return res


def main():
    rng = random.Random(3)
    print("== (1) capacity: tau*(U,b) >= ceil(|U|/b) ==")
    for n in (4, 5):
        w = lower_bound_check(n, None, [1, 2, 3], rng, trials=200)
        for b, (total, viol, tight) in w.items():
            print(f"   n={n} b={b}: recoverable cases={total}, violations={viol}, tight={tight}")

    print("\n== (1b) b=1: single functional x => tau*=n-1 if recoverable; general U => tau*=|U| ==")
    for n in (3, 4, 5):
        single, general = check_b1_claim(n, rng, trials=150)
        print(
            f"   n={n}: single-x cases {single[1]}/{single[0]}; general-U cases {general[1]}/{general[0]}"
        )

    print("\n== (2) repeated damage: E[T] from healthy state, p, b ==")
    for n in (3, 4, 5):
        for p in (0.05, 0.1):
            for b in (1, 2):
                res = run_markov(n, p, b, L_list=())
                line = ", ".join(f"{name}: E[T]={v[0]:.2f}" for name, v in res.items())
                print(f"   n={n} p={p} b={b}: {line}")

    print("\n== (3) conditional theorem check (L in {1,2,4}, K=6) ==")
    for n in (3, 4):
        for p in (0.05, 0.1):
            res = run_markov(n, p, 1, L_list=(1, 2, 4))
            for name, (et, cond) in res.items():
                for L, c in cond.items():
                    print(
                        f"   n={n} p={p} {name} L={L}: q={c['q']:.4g}, "
                        f"surv bound ok={c['ok_surv_bound']}, E[T] bound ok={c['ok_ET_bound']}"
                    )


if __name__ == "__main__":
    main()
