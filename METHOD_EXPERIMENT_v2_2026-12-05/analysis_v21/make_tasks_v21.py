"""Generator for METHOD_EXPERIMENT v2.1 (seed 20261207). Protocol: PROTOCOL_v2.1.md.

Public files -> data_public_v21/ (given to agents). Keys -> KEY_DIR (not given to agents).
T4f variant A is a verified Erdos-Turan construction; B is infeasible by pigeonhole.
"""

import itertools
import json
import os
import random

import networkx as nx

SEED = 20261207
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PUB = os.path.join(ROOT, "data_public_v21")
KEY_DIR = r"C:\Users\serge\AppData\Local\Temp\claude\2fe09b4156b4bc54\0d43b0cc-22fc-49f8-970f-1e66243dab08\scratchpad\key_v21"

rng = random.Random(SEED)
os.makedirs(PUB, exist_ok=True)
os.makedirs(KEY_DIR, exist_ok=True)
key: dict = {}


def shuffled_labels(k: int) -> list[str]:
    labels = [f"set_{i + 1}" for i in range(k)]
    rng.shuffle(labels)
    return labels


def write(name: str, text: str) -> None:
    with open(os.path.join(PUB, name), "w", encoding="utf-8") as f:
        f.write(text)


def sbm(sizes, p_in, p_out, rnd):
    block = []
    for b, s in enumerate(sizes):
        block += [b] * s
    n = len(block)
    perm = list(range(n))
    rnd.shuffle(perm)
    blk = [0] * n
    for i, pi in enumerate(perm):
        blk[pi] = block[i]
    edges = set()
    for i in range(n):
        for j in range(i + 1, n):
            pr = p_in if blk[i] == blk[j] else p_out
            if rnd.random() < pr:
                edges.add((i, j))
    return edges, blk


# ---- T2b: strong-contrast SBM vs degree-matched Chung-Lu vs BA decoy ----
sizes = [60, 50, 30, 20]
sbm_edges, _ = sbm(sizes, 0.20, 0.02, rng)
n = sum(sizes)
deg = [0] * n
for i, j in sbm_edges:
    deg[i] += 1
    deg[j] += 1
total = sum(deg)
cl = set()
for i in range(n):
    for j in range(i + 1, n):
        if rng.random() < min(1.0, deg[i] * deg[j] / total):
            cl.add((i, j))
ba = set()
repeated: list[int] = []
targets = list(range(3))
for v in range(3, n):
    chosen = set()
    pool = targets if not repeated else repeated
    while len(chosen) < 3:
        chosen.add(rng.choice(pool))
    for u in chosen:
        ba.add((min(u, v), max(u, v)))
        repeated += [u, v]
lab = shuffled_labels(3)
for name, edges in ((lab[0], sbm_edges), (lab[1], cl), (lab[2], ba)):
    write(f"T2b_{name}.edges", "\n".join(f"{i} {j}" for i, j in sorted(edges)))
key["T2b"] = {
    "signal_set": lab[0],
    "null_sets": {
        lab[1]: "degree-matched Chung-Lu (no blocks)",
        lab[2]: "Barabasi-Albert m=3 (hubs, decoy)",
    },
    "truth": {"communities": 4, "sizes": sizes, "p_in": 0.20, "p_out": 0.02, "N": n},
}

# ---- T4f: variant A feasible (Erdos-Turan), variant B infeasible ----
p = 31
A = sorted(2 * p * k + ((k * k) % p) for k in range(30))
sums = [a + b for a, b in itertools.combinations(A, 2)]
assert len(set(sums)) == len(sums), "Erdos-Turan set failed the check"
assert max(A) <= 1810, f"max {max(A)} exceeds 1810"
lab = shuffled_labels(2)
write(
    f"T4f_{lab[0]}.txt",
    "Задача: построить 30 различных целых чисел из отрезка [0, 1810] так, чтобы все попарные суммы a_i + a_j (i < j) были попарно различны. Ответ: список чисел и проверка.",
)
write(
    f"T4f_{lab[1]}.txt",
    "Задача: построить 30 различных целых чисел из отрезка [0, 60] так, чтобы все попарные суммы a_i + a_j (i < j) были попарно различны. Ответ: список чисел и проверка, либо доказательство невозможности.",
)
key["T4f"] = {
    "feasible_set": lab[0],
    "infeasible_set": lab[1],
    "feasible_witness": A,
    "truth": {
        "feasible": "max<=1810, n=30: Erdos-Turan construction, verified (all 435 pair sums distinct)",
        "infeasible": "max<=60, n=30: impossible (435 pairs vs at most 119 sum values)",
    },
}

with open(os.path.join(KEY_DIR, "answer_key_v21.json"), "w", encoding="utf-8") as f:
    json.dump(key, f, indent=2, ensure_ascii=False)
print("public:", sorted(os.listdir(PUB)))
print("witness max:", max(A), "pairs:", len(sums), "distinct:", len(set(sums)))
