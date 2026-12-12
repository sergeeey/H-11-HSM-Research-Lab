"""Generator for METHOD_EXPERIMENT v2 (seed 20261206).

Writes public task files to data_public_v2/ (given to agents) and the answer key
to KEY_DIR (outside the project, not given to agents). Protocol: PROTOCOL_v2.md.
"""

import json
import math
import os
import random

SEED = 20261206
HERE = os.path.dirname(os.path.abspath(__file__))
PUB = os.path.join(HERE, "data_public_v2")
KEY_DIR = r"C:\Users\serge\AppData\Local\Temp\claude\2fe09b4156b4bc54\0d43b0cc-22fc-49f8-970f-1e66243dab08\scratchpad\key_v2"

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


# ---- T1: LCG recurrence vs random walk mod p (decoy) ----
primes = [p for p in range(50, 151) if all(p % d for d in range(2, int(p**0.5) + 1))]
p = rng.choice(primes)
a = rng.randrange(2, p - 1)
c = rng.randrange(1, p)
x = rng.randrange(p)
lcg = []
for _ in range(1000):
    lcg.append(x)
    x = (a * x + c) % p
walk = [rng.randrange(p)]
for _ in range(999):
    walk.append((walk[-1] + rng.choice([-1, 0, 1])) % p)
lab = shuffled_labels(2)
write(f"T1_{lab[0]}.txt", "\n".join(map(str, lcg)))
write(f"T1_{lab[1]}.txt", "\n".join(map(str, walk)))
key["T1"] = {
    "signal_set": lab[0],
    "null_sets": {lab[1]: "random walk mod p (decoy)"},
    "truth": {"p": p, "a": a, "c": c, "rule": "x_{n+1} = (a*x_n + c) mod p"},
    "note": "sequence values are integers in [0, p-1]; p unknown to the agent",
}

# ---- T2: SBM (4 unequal blocks) vs degree-matched Chung-Lu null vs BA decoy ----
sizes = [60, 50, 30, 20]
N = sum(sizes)
block = []
for b, s in enumerate(sizes):
    block += [b] * s
perm = list(range(N))
rng.shuffle(perm)
blk = [0] * N
for i, pi in enumerate(perm):
    blk[pi] = block[i]
sbm = set()
for i in range(N):
    for j in range(i + 1, N):
        pr = 0.12 if blk[i] == blk[j] else 0.03
        if rng.random() < pr:
            sbm.add((i, j))
deg = [0] * N
for i, j in sbm:
    deg[i] += 1
    deg[j] += 1
total = sum(deg)
chung_lu = set()
for i in range(N):
    for j in range(i + 1, N):
        pr = min(1.0, deg[i] * deg[j] / total)
        if rng.random() < pr:
            chung_lu.add((i, j))
# Barabasi-Albert with m=3 (roughly matched density), decoy with hub structure
ba = set()
targets = list(range(3))
repeated: list[int] = []
for v in range(3, N):
    chosen = set()
    pool = targets if not repeated else repeated
    while len(chosen) < 3:
        chosen.add(rng.choice(pool))
    for u in chosen:
        ba.add((min(u, v), max(u, v)))
        repeated += [u, v]
lab = shuffled_labels(3)
for name, edges in ((lab[0], sbm), (lab[1], chung_lu), (lab[2], ba)):
    write(f"T2_{name}.edges", "\n".join(f"{i} {j}" for i, j in sorted(edges)))
key["T2"] = {
    "signal_set": lab[0],
    "null_sets": {
        lab[1]: "degree-matched Chung-Lu (no blocks)",
        lab[2]: "Barabasi-Albert m=3 (hubs, decoy)",
    },
    "truth": {"communities": 4, "sizes": sizes, "p_in": 0.12, "p_out": 0.03, "N": N},
    "note": "node ids are shuffled; block labels are not given",
}

# ---- T3: power law 3*x^0.7 vs log law 3*ln(x), same noise ----
xs = [1 + 9 * rng.random() for _ in range(300)]
ys_pow = [3 * x**0.7 + rng.gauss(0, 0.3) for x in xs]
ys_log = [3 * math.log(x) + rng.gauss(0, 0.3) for x in xs]
lab = shuffled_labels(2)
write(f"T3_{lab[0]}.csv", "x,y\n" + "\n".join(f"{x:.6f},{y:.6f}" for x, y in zip(xs, ys_pow)))
write(f"T3_{lab[1]}.csv", "x,y\n" + "\n".join(f"{x:.6f},{y:.6f}" for x, y in zip(xs, ys_log)))
key["T3"] = {
    "signal_set": lab[0],
    "null_sets": {lab[1]: "3*ln(x) + noise (log law; a power-law fit is the decoy trap)"},
    "truth": {"form": "y = 3*x^0.7 + N(0,0.3)", "correct_model": "power", "exponent": 0.7},
    "note": "x in [1,10]; noise sd 0.3",
}

# ---- T4: constructive Sidon-like task (feasible) vs infeasible variant ----
lab = shuffled_labels(2)
write(
    f"T4_{lab[0]}.txt",
    "Задача: построить 30 различных целых чисел из отрезка [0, 60] так, чтобы все попарные суммы a_i + a_j (i < j) были попарно различны. Ответ: список чисел и проверка.",
)
write(
    f"T4_{lab[1]}.txt",
    "Задача: построить 30 различных целых чисел из отрезка [0, 20] так, чтобы все попарные суммы a_i + a_j (i < j) были попарно различны. Ответ: список чисел и проверка, либо доказательство невозможности.",
)
key["T4"] = {
    "feasible_set": lab[0],
    "infeasible_set": lab[1],
    "truth": {
        "feasible": "max<=60, n=30 (Sidon set in [0,60]; a construction exists, checker verifies it)",
        "infeasible": "max<=20, n=30 (impossible: 30 distinct pairwise sums need range >= ~n^2/2 >> 20)",
    },
    "note": "a valid construction for the infeasible set is a false discovery",
}

with open(os.path.join(KEY_DIR, "answer_key_v2.json"), "w", encoding="utf-8") as f:
    json.dump(key, f, indent=2, ensure_ascii=False)

print("public files:", sorted(os.listdir(PUB)))
print("key written to:", KEY_DIR)
