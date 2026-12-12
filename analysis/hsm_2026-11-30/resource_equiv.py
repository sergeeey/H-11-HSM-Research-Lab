"""Resource-equivalent comparisons of internal organizations (02.12.2026).

Resources are held fixed as the multiset of physical parameters:
  natural rates {d_k = d0 + eta*k}, transfer e0, and repair probabilities.
Comparisons are made between organizations that differ only in ROUTING (which
channel repairs which state, or whether D2 repairs to G or to D1), never in the
numbers that are spent.

For each organization we report:
  dimV      = minimal predictive dimension (rank of the Hankel of the reward), exact;
  Fmax(T)   = max over open-loop words of length T of expected cumulative reward from G_0;
  Fmin(T)   = min over words (guaranteed reward);
  Fmean(T)  = average over all words (uniform open-loop protocol);
  rho(T)    = Fmin/Fmax (reproducibility of the reserve under worst-case protocol).

Run:  python resource_equiv.py
"""

from fractions import Fraction as F

from hankel_exact import idx, matrix, observable_dim


def reward_stats(K, full, P, T):
    n = 3 * (K + 1)
    M = {0: matrix(K, full, P, 0), 1: matrix(K, full, P, 1)}
    c = [F(0)] * n
    for k in range(K + 1):
        c[idx(k, 0)] = F(1)
    x0 = [F(0)] * n
    x0[idx(0, 0)] = F(1)
    totals = []

    def dfs(x, depth, acc):
        if depth == T:
            totals.append(acc)
            return
        for a in (0, 1):
            y = [sum((M[a][i][j] * x[j] for j in range(n) if x[j] != 0), F(0)) for i in range(n)]
            dfs(y, depth + 1, acc + sum(c[i] * y[i] for i in range(n)))

    dfs(x0, 0, F(0))
    fmax, fmin = max(totals), min(totals)
    fmean = sum(totals, F(0)) / len(totals)
    return fmax, fmin, fmean


def report(label, K, full, P, T):
    dimV = observable_dim(K, full, P)[0]
    fmax, fmin, fmean = reward_stats(K, full, P, T)
    rho = fmin / fmax
    print(
        f"{label:38s} K={K} T={T} dimV={dimV:2d} Fmax={float(fmax):.4f} "
        f"Fmin={float(fmin):.4f} Fmean={float(fmean):.4f} rho={float(rho):.4f}"
    )
    return dimV, fmax, fmin, fmean


if __name__ == "__main__":
    d0, eta, e0 = F(1, 5), F(1, 10), F(3, 10)
    a, b = F(1, 2), F(1, 3)

    print("== (A) routing swap of repair channels: (r1,r2)=(1/2,1/3) vs (1/3,1/2), full repair ==")
    for K in (2, 3):
        for T in (6, 8):
            report("r=(1/2,1/3)", K, True, (d0, eta, e0, a, b), T)
            report("r=(1/3,1/2) [swapped]", K, True, (d0, eta, e0, b, a), T)

    print("\n== (B) routing of D2 repair: to G (full) vs to D1 (partial), same r2=1/3, r1=1/2 ==")
    for K in (2, 3):
        for T in (6, 8):
            report("D2->G (full)", K, True, (d0, eta, e0, a, b), T)
            report("D2->D1 (partial)", K, False, (d0, eta, e0, a, b), T)
