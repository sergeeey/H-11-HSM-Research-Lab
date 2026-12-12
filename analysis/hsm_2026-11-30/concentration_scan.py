"""Robustness of the concentration effect at fixed total repair budget (02.12.2026).

For each parameter point (d0, eta, e0, s, K) with budget s = r1 + r2 fixed:
  compare the concentrated organization (r2 = 0, all repair on the shallow state)
  with the best unequal split (max Fmax over splits with r2 > 0 and r1 != r2)
  and with the equalized split r1 = r2 = s/2.
Reports dimV and Fmax, Fmin at horizon T.
Question: is r2 = 0 always Pareto-better (lower dimV, higher Fmax) than every split with r2 > 0?

Run:  python concentration_scan.py
"""

from fractions import Fraction as F
import itertools

from hankel_exact import observable_dim
from resource_equiv import reward_stats


def evaluate(K, P, T):
    d0, eta, e0, r1, r2 = P
    dim_c = observable_dim(K, True, P)[0]
    fmax_c, fmin_c, _ = reward_stats(K, True, P, T)
    return dim_c, fmax_c, fmin_c


def main():
    T = 6
    rows = []
    d0s = [F(1, 10), F(1, 5)]
    etas = [F(1, 20), F(1, 10)]
    e0s = [F(1, 10), F(3, 10), F(3, 5)]
    ss = [F(1, 2), F(5, 6), F(1)]
    Ks = [2, 3]
    total = 0
    dominated = 0
    for d0, eta, e0, s, K in itertools.product(d0s, etas, e0s, ss, Ks):
        if d0 + eta * K >= 1:
            continue
        fr = [s * F(j, 4) for j in (1, 2, 3)] + [s]  # splits: r1 = s/4, s/2 (equal), 3s/4, s
        best_unequal = None
        equal_stats = None
        conc_stats = None
        for r1 in fr:
            r2 = s - r1
            P = (d0, eta, e0, r1, r2)
            if r2 == 0:
                conc_stats = (r1, evaluate(K, P, T))
            elif r1 == r2:
                equal_stats = evaluate(K, P, T)
            else:
                st = evaluate(K, P, T)
                if best_unequal is None or st[1] > best_unequal[1][1]:
                    best_unequal = (r1, st)
        if conc_stats is None or best_unequal is None:
            continue
        total += 1
        r1c, (dc, fmc, fnc) = conc_stats
        rb, (db, fmb, fnb) = best_unequal
        pareto = dc < db and fmc >= fmb
        if pareto:
            dominated += 1
        eq_txt = (
            f"equal dim={equal_stats[0]} Fmax={float(equal_stats[1]):.4f}"
            if equal_stats
            else "equal n/a"
        )
        print(
            f"d0={str(d0):>4} eta={str(eta):>4} e0={str(e0):>4} s={str(s):>4} K={K} | "
            f"conc dim={dc} Fmax={float(fmc):.4f} Fmin={float(fnc):.4f} | "
            f"best-unequal r1={str(rb):>5} dim={db} Fmax={float(fmb):.4f} | {eq_txt} | "
            f"Pareto={pareto}"
        )
    print(
        f"\nconcentration Pareto-dominates best unequal split in {dominated}/{total} configurations (T={T})"
    )


if __name__ == "__main__":
    main()
