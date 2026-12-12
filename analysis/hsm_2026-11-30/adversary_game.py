"""Adversarial damage: safety game on damage sets (03.12.2026).

Turn order: controller repairs S (subset of available damaged, |S| <= b), then adversary damages
A (subset of the functional components after repair, |A| <= d). Dead = next damage set contains a
nonempty trap (V is always a trap). The controller wins from D if it can avoid death forever.

Greatest fixed point: W_0 = living sets; W_{i+1} = {D in W_i : exists S such that for all A:
(D minus S) union A is in W_i}.

Predictions to test (from the reviewer's analysis):
  complete graph (R=D): survives forever iff d <= b and d < n (for the healthy start).
  ring (R=D): survives iff d <= 1 for every b (to be tested; not assumed).

Run:  python adversary_game.py
"""

import itertools

from and_or_recovery import in_masks, is_trap


def available(D, Rm, Dm, n):
    out = []
    for i in range(n):
        if (D >> i) & 1 and (Rm[i] & ~D) != 0 and (Dm[i] & ~D) != 0:
            out.append(i)
    return out


def subsets_upto(items, kmax):
    for size in range(0, kmax + 1):
        for c in itertools.combinations(items, size):
            m = 0
            for i in c:
                m |= 1 << i
            yield m


def solve_safety(Rm, Dm, n, b, d):
    N = 1 << n
    traps = [T for T in range(1, N) if is_trap(T, Rm, Dm, n)]

    def dead(X):
        return any((T & ~X) == 0 for T in traps)

    living = [X for X in range(N) if not dead(X)]
    W = set(living)
    changed = True
    while changed:
        changed = False
        new_W = set()
        for D in W:
            av = available(D, Rm, Dm, n)
            won = False
            for S in subsets_upto(av, b):
                D1 = D & ~S
                functional = [i for i in range(n) if not (D1 >> i) & 1]
                ok = True
                for A in subsets_upto(functional, d):
                    if (D1 | A) not in W:
                        ok = False
                        break
                if ok:
                    won = True
                    break
            if won:
                new_W.add(D)
        if new_W != W:
            W = new_W
            changed = True
    return 0 in W, W


def families(n):
    cyc = [(j, (j + 1) % n) for j in range(n)]
    star = [(0, i) for i in range(1, n)] + [(i, 0) for i in range(1, n)]
    comp = [(j, i) for i in range(n) for j in range(n) if i != j]
    return {
        "ring R=D": (cyc, cyc),
        "star R=D": (star, star),
        "complete R=D": (comp, comp),
        "ring R, complete D": (cyc, comp),
    }


def main():
    for n in (4, 5, 6):
        print(f"== n={n}: survives forever from healthy start? (rows: family; cols: b,d) ==")
        for name, (aR, aD) in families(n).items():
            Rm = in_masks(aR, n)
            Dm = in_masks(aD, n)
            row = []
            for b in (1, 2, 3):
                for d in (1, 2, 3):
                    if d >= n:
                        continue
                    ok, _ = solve_safety(Rm, Dm, n, b, d)
                    row.append(f"b{b}d{d}:{'S' if ok else 'x'}")
            print(f"   {name:20s} " + " ".join(row))
        # prediction check for complete graph
        comp_ok = []
        aR, aD = families(n)["complete R=D"]
        Rm = in_masks(aR, n)
        Dm = in_masks(aD, n)
        for b in (1, 2, 3):
            for d in (1, 2, 3):
                if d >= n:
                    continue
                ok, _ = solve_safety(Rm, Dm, n, b, d)
                pred = d <= b and d < n
                comp_ok.append(ok == pred)
        print(f"   complete-graph prediction (d<=b and d<n) matches all cases: {all(comp_ok)}")


if __name__ == "__main__":
    main()
