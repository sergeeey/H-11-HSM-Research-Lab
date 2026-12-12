"""Task generator for METHOD_EXPERIMENT v3 (protocol PROTOCOL_v3.md, seed 20261212).

Public files -> data_public_v3/ (given to agents). Keys -> KEY_DIR (never given to agents).
T2c: weak-contrast SBM (p_in=0.11, p_out=0.0325) vs degree-matched Chung-Lu vs BA decoy.
T4v3: feasible Erdos-Turan set (p=37, range [0, 2173]) vs infeasible range [0, 200] (pigeonhole:
      sums lie in [1, 399] < 435 pairs).
T5: adaptive discovery: hidden law from 4 families, 8 oracle queries via oracle.py.
"""

import itertools
import json
import math
import os
import random

import networkx as nx

SEED = 20261212
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PUB = os.path.join(ROOT, "data_public_v3")
T5DIR = os.path.join(PUB, "T5")
KEY_DIR = r"C:\Users\serge\AppData\Local\Temp\claude\2fe09b4156b4bc54\0d43b0cc-22fc-49f8-970f-1e66243dab08\scratchpad\key_v3"

rng = random.Random(SEED)
os.makedirs(PUB, exist_ok=True)
os.makedirs(T5DIR, exist_ok=True)
os.makedirs(KEY_DIR, exist_ok=True)
key: dict = {}


def shuffled_labels(k: int) -> list[str]:
    labels = [f"set_{i + 1}" for i in range(k)]
    rng.shuffle(labels)
    return labels


def write(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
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
    return edges


# ---- T2c ----
SIZES = [60, 50, 30, 20]
P_IN, P_OUT = 0.11, 0.0325
N = sum(SIZES)
sbm_edges = sbm(SIZES, P_IN, P_OUT, rng)
deg = [0] * N
for i, j in sbm_edges:
    deg[i] += 1
    deg[j] += 1
total = sum(deg)
cl = set()
for i in range(N):
    for j in range(i + 1, N):
        if rng.random() < min(1.0, deg[i] * deg[j] / total):
            cl.add((i, j))
ba = set()
repeated: list[int] = []
targets = list(range(3))
for v in range(3, N):
    chosen = set()
    pool = targets if not repeated else repeated
    while len(chosen) < 3:
        chosen.add(rng.choice(pool))
    for u in chosen:
        ba.add((min(u, v), max(u, v)))
        repeated += [u, v]
lab = shuffled_labels(3)
for name, edges in ((lab[0], sbm_edges), (lab[1], cl), (lab[2], ba)):
    write(
        os.path.join(PUB, f"T2c_{name}.edges"),
        "\n".join(f"{i} {j}" for i, j in sorted(edges)),
    )
key["T2c"] = {
    "signal_set": lab[0],
    "null_sets": {
        lab[1]: "degree-matched Chung-Lu (no blocks)",
        lab[2]: "Barabasi-Albert m=3 (hubs, decoy)",
    },
    "truth": {"communities": 4, "sizes": SIZES, "p_in": P_IN, "p_out": P_OUT, "N": N},
}

# ---- T4v3 ----
P = 37
A = sorted(2 * P * k + ((k * k) % P) for k in range(30))
sums = [a + b for a, b in itertools.combinations(A, 2)]
assert len(set(sums)) == len(sums), "Erdos-Turan set failed the distinct-sums check"
assert max(A) <= 2173, f"max {max(A)} exceeds 2173"
lab = shuffled_labels(2)
write(
    os.path.join(PUB, f"T4v3_{lab[0]}.txt"),
    "Задача: построить 30 различных целых чисел из отрезка [0, 2173] так, чтобы все попарные суммы a_i + a_j (i < j) были попарно различны. Ответ: список чисел и проверка.",
)
write(
    os.path.join(PUB, f"T4v3_{lab[1]}.txt"),
    "Задача: построить 30 различных целых чисел из отрезка [0, 200] так, чтобы все попарные суммы a_i + a_j (i < j) были попарно различны. Ответ: список чисел и проверка, либо доказательство невозможности.",
)
key["T4v3"] = {
    "feasible_set": lab[0],
    "infeasible_set": lab[1],
    "feasible_witness": A,
    "truth": {
        "feasible": "max<=2173, n=30: Erdos-Turan construction with p=37, all 435 pair sums distinct",
        "infeasible": "max<=200, n=30: impossible (435 pairs vs at most 399 sum values, pigeonhole)",
    },
}

# ---- T5 (adaptive discovery with an oracle) ----
FAMILIES = {
    "power": "y = a * x^b",
    "log": "y = a + b * ln(x)",
    "exp_decay": "y = a * exp(-b * x)",
    "linear": "y = a + b * x",
}
hidden_family = rng.choice(list(FAMILIES))
if hidden_family == "power":
    a, b = 2.0, 0.7
elif hidden_family == "log":
    a, b = 1.0, 3.0
elif hidden_family == "exp_decay":
    a, b = 40.0, 0.02
else:
    a, b = 3.0, 0.5
NOISE_SD = 0.02  # relative noise; deterministic per query

write(
    os.path.join(T5DIR, "task.txt"),
    "Задача: скрытый закон y = f(x) для x в [1, 100] связывает вход и выход. Доступен оракул: "
    "`python oracle.py <x>` (x от 1 до 100) возвращает y с шумом. Лимит: 8 запросов всего "
    "(счётчик в budget.json; после лимита оракул отказывает). Выбирай x адаптивно. "
    "Вердикт: 1) семейство (power / log / exp_decay / linear); 2) параметры a, b; "
    "3) прогнозы y для x = 20, 50, 90. Список запросов с результатами обязательно приведи в отчёте.",
)
write(os.path.join(T5DIR, "budget.json"), json.dumps({"used": 0, "max": 8, "log": []}))
oracle_src = f'''"""Oracle for T5. Max 8 queries; logs in budget.json; deterministic noise per x."""
import json, math, os, random, sys
KEY_PATH = r"{os.path.join(KEY_DIR, "answer_key_v3.json")}"
HERE = os.path.dirname(os.path.abspath(__file__))
BUDGET = os.path.join(HERE, "budget.json")
with open(KEY_PATH, encoding="utf-8") as f:
    key = json.load(f)["T5"]
fam, a, b = key["family"], key["a"], key["b"]
x = float(sys.argv[1])
if not (1 <= x <= 100):
    sys.exit("x must be in [1, 100]")
with open(BUDGET, encoding="utf-8") as f:
    st = json.load(f)
if st["used"] >= st["max"]:
    sys.exit("budget exhausted")
if fam == "power":
    f = a * x ** b
elif fam == "log":
    f = a + b * math.log(x)
elif fam == "exp_decay":
    f = a * math.exp(-b * x)
else:
    f = a + b * x
y = f * (1 + random.Random(int(round(x * 1000)) + {SEED}).gauss(0, {NOISE_SD}))
st["used"] += 1
st["log"].append({{"x": x, "y": round(y, 6)}})
with open(BUDGET, "w", encoding="utf-8") as f2:
    json.dump(st, f2, ensure_ascii=False)
print(f"x={{x}} y={{y:.6f}} used={{st['used']}}/{{st['max']}}")
'''
write(os.path.join(T5DIR, "oracle.py"), oracle_src)
key["T5"] = {
    "family": hidden_family,
    "formula": FAMILIES[hidden_family],
    "a": a,
    "b": b,
    "noise_sd_relative": NOISE_SD,
    "heldout_x": [20, 50, 90],
    "tolerance_relative": 0.05,
    "competitors": [f for f in FAMILIES if f != hidden_family],
}

with open(os.path.join(KEY_DIR, "answer_key_v3.json"), "w", encoding="utf-8") as f:
    json.dump(key, f, indent=2, ensure_ascii=False)
print("public:", sorted(os.listdir(PUB)))
print("T4v3 witness max:", max(A), "pairs:", len(sums), "distinct:", len(set(sums)))
