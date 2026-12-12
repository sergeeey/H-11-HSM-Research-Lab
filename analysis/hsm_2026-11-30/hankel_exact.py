"""Exact (rational) minimal dimension of the reward functional, structural-memory model, 02.12.2026.

Model (same as structural_memory_rank.py, but exact Fractions and linear matrices):
  state x in R^n, n = 3(K+1), index(k,h) = 3k+h, h: 0=G, 1=D1, 2=D2.
  one step under action a is linear: x' = M_a x.  Reward per step = c^T x with c = indicator of G (all k).

Facts used (proved in RESULTS_structural_memory_2026-12-02b.md):
  (i)  Hankel H[u,v] = sum_t c^T M_{v_t}...M_{v_1} mu_u  factorises through mu_u, so rank(H_inf) <= n.
  (ii) rank(H_inf) = dim V, where V = span{ c^T W : W a nonempty product of M_0, M_1 }
       (the observability space of the reward output).  Computed by closure under right
       multiplication by M_0, M_1 starting from c^T M_0, c^T M_1 (exact, terminates in <= n steps).
  (iii) dim N = n - dim V is the dimension of the maximal (M_0,M_1)-invariant subspace inside ker c^T
       (unobservable subspace, Kalman).
Cross-check: truncated Hankel rank with words of length <= L (lower bound of rank(H_inf), nondecreasing in L).

Run:  python hankel_exact.py
"""

from fractions import Fraction as F
import itertools

ParamSet = tuple  # (d0, eta, e0, r1, r2)


def idx(k, h):
    return 3 * k + h


def step_exact(m, a, K, full, P):
    d0, eta, e0, r1, r2 = P
    n = 3 * (K + 1)
    new = [F(0)] * n
    for k in range(K + 1):
        for h in range(3):
            p = m[idx(k, h)]
            if p == 0:
                continue
            branches = [(k, h, F(1))]
            if a == 1:
                k1 = min(k + 1, K)
                if h == 1:
                    branches = [(k1, 0, r1), (k1, 1, 1 - r1)]
                elif h == 2:
                    if full:
                        branches = [(k1, 0, r2), (k1, 2, 1 - r2)]
                    else:
                        branches = [(k1, 1, r2), (k1, 2, 1 - r2)]
                else:
                    branches = [(k1, 0, F(1))]
            for kb, hb, pb in branches:
                if hb == 0:
                    dk = d0 + eta * kb
                    outs = [(kb, 1, dk), (kb, 0, 1 - dk)]
                elif hb == 1:
                    outs = [(kb, 2, e0), (kb, 1, 1 - e0)]
                else:
                    outs = [(kb, 2, F(1))]
                for kc, hc, pc in outs:
                    new[idx(kc, hc)] += p * pb * pc
    return new


def matrix(K, full, P, a):
    n = 3 * (K + 1)
    cols = []
    for j in range(n):
        e = [F(0)] * n
        e[j] = F(1)
        cols.append(step_exact(e, a, K, full, P))
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def rowmul(r, M):
    n = len(M)
    return [sum((r[i] * M[i][j] for i in range(n) if r[i] != 0), F(0)) for j in range(n)]


class Basis:
    def __init__(self):
        self.items = []  # (pivot, vector)

    def reduce(self, v):
        v = list(v)
        for pc, b in self.items:
            if v[pc] != 0:
                f = v[pc] / b[pc]
                v = [vi - f * bi for vi, bi in zip(v, b)]
        return v

    def add(self, v):
        v = self.reduce(v)
        for j, x in enumerate(v):
            if x != 0:
                self.items.append((j, v))
                return True
        return False

    def dim(self):
        return len(self.items)


def observable_dim(K, full, P):
    """dim V = rank of reward observability space (= rank of Hankel H_inf)."""
    n = 3 * (K + 1)
    M0 = matrix(K, full, P, 0)
    M1 = matrix(K, full, P, 1)
    c = [F(0)] * n
    for k in range(K + 1):
        c[idx(k, 0)] = F(1)
    basis = Basis()
    queue = [rowmul(c, M0), rowmul(c, M1)]
    while queue:
        r = queue.pop()
        if basis.add(r):
            queue.append(rowmul(r, M0))
            queue.append(rowmul(r, M1))
    return basis.dim(), n


def reachable_dim(K, full, P):
    n = 3 * (K + 1)
    M0 = matrix(K, full, P, 0)
    M1 = matrix(K, full, P, 1)
    basis = Basis()
    x0 = [F(0)] * n
    x0[idx(0, 0)] = F(1)
    queue = [x0]
    while queue:
        x = queue.pop()
        if basis.add(x):
            for M in (M0, M1):
                queue.append(
                    [sum((M[i][j] * x[j] for j in range(n) if x[j] != 0), F(0)) for i in range(n)]
                )
    return basis.dim()


def hankel_truncated_rank(K, full, P, L):
    n = 3 * (K + 1)
    M = {0: matrix(K, full, P, 0), 1: matrix(K, full, P, 1)}
    words = [w for length in range(L + 1) for w in itertools.product((0, 1), repeat=length)]
    x0 = [F(0)] * n
    x0[idx(0, 0)] = F(1)
    pasts = []
    for w in words:
        x = x0
        for a in w:
            x = [sum((M[a][i][j] * x[j] for j in range(n) if x[j] != 0), F(0)) for i in range(n)]
        pasts.append(x)
    c = [F(0)] * n
    for k in range(K + 1):
        c[idx(k, 0)] = F(1)
    futures = [w for w in words if len(w) >= 1]
    H = []
    for x in pasts:
        row = []
        for v in futures:
            y = x
            total = F(0)
            for a in v:
                y = [
                    sum((M[a][i][j] * y[j] for j in range(n) if y[j] != 0), F(0)) for i in range(n)
                ]
                total += sum(c[i] * y[i] for i in range(n))
            row.append(total)
        H.append(row)
    b = Basis()
    for row in H:
        b.add(row)
    return b.dim()


PARAMS = {
    "base": (F(1, 5), F(1, 10), F(3, 10), F(4, 5), F(4, 5)),
    "alt1": (F(1, 3), F(1, 4), F(1, 2), F(1, 2), F(1, 3)),
    "alt2": (F(1, 7), F(1, 5), F(2, 5), F(9, 10), F(2, 3)),
    "r1=1,r2=1": (F(1, 5), F(1, 10), F(3, 10), F(1), F(1)),
    "r2=0": (F(1, 5), F(1, 10), F(3, 10), F(4, 5), F(0)),
}


if __name__ == "__main__":
    for name, P in PARAMS.items():
        print(f"== params {name} ==")
        for K in range(1, 6):
            dfull, n = observable_dim(K, True, P)
            dpart, _ = observable_dim(K, False, P)
            rf = reachable_dim(K, True, P)
            rp = reachable_dim(K, False, P)
            line = (
                f"K={K} n={n} reach(full,partial)=({rf},{rp}) "
                f"dimV full={dfull} partial={dpart} | unobs N full={n - dfull} partial={n - dpart}"
            )
            if K <= 2:
                hf = hankel_truncated_rank(K, True, P, 4)
                hp = hankel_truncated_rank(K, False, P, 4)
                line += f" | Hankel L=4 full={hf} partial={hp}"
            print(line)
