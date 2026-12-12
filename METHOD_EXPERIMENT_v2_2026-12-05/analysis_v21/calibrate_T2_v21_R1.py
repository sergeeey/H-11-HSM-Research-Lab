"""Power calibration for T2 (protocol v2.1 section 2). Seed 20261207.

Reference detector: max Louvain modularity Q (best of 5 seeds) z-scored against
50 double-edge-swap rewirings of the same graph (degree preserved).
Power = share of SBM graphs with z >= 1.645 (one-sided 5%). FPR = same share on
degree-matched Chung-Lu null graphs. Writes calibration_v21.txt.
"""

import os
import random

import networkx as nx
import numpy as np

SEED = 20261207
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "calibration_v21_R1.txt")
SIZES = [60, 50, 30, 20]
N = sum(SIZES)
N_GRAPHS = 40
N_REWIRE = 50


def sbm(p_in, p_out, rnd):
    block = []
    for b, s in enumerate(SIZES):
        block += [b] * s
    perm = list(range(N))
    rnd.shuffle(perm)
    blk = [0] * N
    for i, pi in enumerate(perm):
        blk[pi] = block[i]
    g = nx.Graph()
    g.add_nodes_from(range(N))
    for i in range(N):
        for j in range(i + 1, N):
            if rnd.random() < (p_in if blk[i] == blk[j] else p_out):
                g.add_edge(i, j)
    return g


def chung_lu_like(deg_seq, rnd):
    total = sum(deg_seq)
    g = nx.Graph()
    g.add_nodes_from(range(N))
    for i in range(N):
        for j in range(i + 1, N):
            if rnd.random() < min(1.0, deg_seq[i] * deg_seq[j] / total):
                g.add_edge(i, j)
    return g


def max_q(g, seeds=5):
    best = -1.0
    for s in range(seeds):
        comms = nx.community.louvain_communities(g, seed=s)
        best = max(best, nx.community.modularity(g, comms))
    return best


def z_score(g, rnd):
    q_obs = max_q(g)
    nulls = []
    h = g.copy()
    for _ in range(N_REWIRE):
        h = h.copy()
        nx.double_edge_swap(
            h, nswap=2 * h.number_of_edges(), max_tries=10**6, seed=rnd.randrange(10**9)
        )
        nulls.append(max_q(h, seeds=5))
    mu, sd = float(np.mean(nulls)), float(np.std(nulls, ddof=1))
    return (q_obs - mu) / sd if sd > 0 else 0.0


def main():
    rnd = random.Random(SEED)
    z_sbm, z_null = [], []
    for _ in range(N_GRAPHS):
        g = sbm(0.12, 0.03, rnd)
        z_sbm.append(z_score(g, rnd))
    for _ in range(N_GRAPHS):
        g_ref = sbm(0.12, 0.03, rnd)  # degree source for the null
        deg = [g_ref.degree(i) for i in range(N)]
        g = chung_lu_like(deg, rnd)
        z_null.append(z_score(g, rnd))
    power = float(np.mean(np.array(z_sbm) >= 1.645))
    fpr = float(np.mean(np.array(z_null) >= 1.645))
    lines = [
        "Калибровка T2 (протокол v2.1, раздел 2)",
        f"SBM: sizes={SIZES}, p_in=0.12, p_out=0.03, graphs={N_GRAPHS}",
        f"null: Chung-Lu with SBM degrees, graphs={N_GRAPHS}",
        f"rewirings per graph={N_REWIRE}, detector=max Louvain Q (5 seeds, SAME for observed and null: R1 fix)",
        f"z SBM: mean={np.mean(z_sbm):.2f}, median={np.median(z_sbm):.2f}",
        f"z null: mean={np.mean(z_null):.2f}, median={np.median(z_null):.2f}",
        f"POWER at 5% (one-sided) = {power:.2f}",
        f"FPR on null = {fpr:.2f}",
    ]
    if power >= 0.8:
        verdict = "power >= 0.8: T2 is detectable by this detector; a null result would indicate method failure"
    elif power < 0.5:
        verdict = "power < 0.5: T2 is below this detector's threshold; T2 null results are not informative; T2b is the sensitivity test"
    else:
        verdict = "power 0.5..0.8: partial; interpret T2 with caution"
    lines.append("Interpretation: " + verdict)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
