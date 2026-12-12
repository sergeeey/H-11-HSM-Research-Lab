"""Structural exponent rho of the stationary weight of the good state under rare repairs (01.12.2026).

Graph model: states 0..n-1; edges are either 'natural' (weight w_n = 0.3, order 1) or 'repair' (weight p,
rare). Row i: sum of out-weights <= 1, remaining mass stays at i (self-loop).
Markov chain tree theorem: W_r = sum over spanning in-trees T rooted at r of prod_{i != r} P[i, parent_T(i)].
pi_r ~ W_r. Let e_r = min over in-trees rooted at r of #repair edges (the p-exponent of W_r).
Predicted exponent of the good state G relative to the dominant states: rho = e_G - min_r e_r.
We check rho against a numerical fit of log pi_G vs log p.
"""

import itertools

import numpy as np

NAT = 0.3


def matrix(n, edges, p):
    P = np.zeros((n, n))
    for i, j, typ in edges:
        P[i, j] = p if typ == "r" else NAT
    for i in range(n):
        s = P[i].sum()
        if s > 1 - 1e-12:
            raise ValueError("row mass > 1")
        P[i, i] = 1 - s
    return P


def stationary(P):
    w, v = np.linalg.eig(P.T)
    i = np.argmin(np.abs(w - 1))
    pi = np.real(v[:, i])
    return pi / pi.sum()


def fit_exponent(n, edges, G, ps=(1e-3, 3e-4, 1e-4)):
    vals = []
    for p in ps:
        pi = stationary(matrix(n, edges, p))
        vals.append(pi[G])
    x = np.log(np.array(ps))
    y = np.log(np.array(vals))
    return np.polyfit(x, y, 1)[0]


def min_repair_trees(n, edges, root):
    """Minimum number of repair edges over spanning in-trees rooted at root (brute force, n small)."""
    out = {i: [] for i in range(n)}
    for i, j, typ in edges:
        out[i].append((j, 1 if typ == "r" else 0))
    others = [i for i in range(n) if i != root]
    best = None
    choices = [out[i] for i in others]
    for combo in itertools.product(*choices):
        parent = {others[k]: combo[k] for k in range(len(others))}
        # acyclicity: follow parents to root
        ok = True
        cost = 0
        for i in others:
            seen = set()
            cur = i
            while cur != root:
                if cur in seen:
                    ok = False
                    break
                seen.add(cur)
                cur = parent[cur][0]
            if not ok:
                break
            cost += parent[i][1]
        if ok and (best is None or cost < best):
            best = cost
    return best  # None if no in-tree exists


def analyse(name, n, edges, G):
    e = {r: min_repair_trees(n, edges, r) for r in range(n)}
    e_valid = {r: v for r, v in e.items() if v is not None}
    dom = min(e_valid.values())
    rho_pred = e_valid[G] - dom if G in e_valid else None
    rho_fit = fit_exponent(n, edges, G)
    print(
        f"{name}: tree exponents e_r = {e_valid}; predicted rho = {rho_pred}; fitted exponent of pi_G = {rho_fit:.3f}"
    )


if __name__ == "__main__":
    # Trap T = state 2 (natural degradation moves G..): states 0=G, 1=A, 2=T (trap), 3=B.
    # 1) series: T->A->G (two repairs in sequence)
    analyse(
        "series 2 repairs", 3, [(0, 2, "n"), (2, 1, "n"), (1, 0, "r"), (2, 0, "r")], G=0
    ) if False else None
    # chain T -> A -> G (2 repair steps)
    analyse("chain, 2 repairs (trap T->A->G)", 3, [(0, 2, "n"), (2, 1, "r"), (1, 0, "r")], G=0)
    # chain T -> A -> B -> G (3 repairs)
    analyse("chain, 3 repairs", 4, [(0, 3, "n"), (3, 2, "r"), (2, 1, "r"), (1, 0, "r")], G=0)
    # parallel: direct repair T->G (1) and T->A->G (2): min should be 1
    analyse(
        "parallel: direct repair (1) and 2-step repair",
        3,
        [(0, 2, "n"), (2, 0, "r"), (2, 1, "r"), (1, 0, "r")],
        G=0,
    )
    # parallel: two 2-step routes via A and B
    analyse(
        "parallel: two 2-step routes",
        4,
        [(0, 3, "n"), (3, 1, "r"), (1, 0, "r"), (3, 2, "r"), (2, 0, "r")],
        G=0,
    )
    # branching with natural forward edge from A to T (cycle): T->A->G with back edge A->T natural
    analyse(
        "cycle with natural back-edge", 3, [(0, 2, "n"), (2, 1, "r"), (1, 0, "r"), (1, 2, "n")], G=0
    )
