import random, math, json, os
BASE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(BASE, "data"); K = os.path.join(BASE, "key")
os.makedirs(D, exist_ok=True); os.makedirs(K, exist_ok=True)
rng = random.Random(20261205)
key = {}

def assign(task):
    # randomly assign signal/null to neutral names set_1 / set_2
    flip = rng.random() < 0.5
    return ("set_1", "set_2") if not flip else ("set_2", "set_1")

# Task A: sequence with hidden deterministic recurrence mod 101
n1, n2 = assign("A")
x = rng.randrange(101); seq = []
for _ in range(1000):
    seq.append(x); x = (37 * x + 11) % 101
rnd = [rng.randrange(101) for _ in range(1000)]
sig = {"signal": seq, "null": rnd}
signal_name = n1
with open(os.path.join(D, f"taskA_{n1}.txt"), "w") as f: f.write("\n".join(map(str, seq)))
with open(os.path.join(D, f"taskA_{n2}.txt"), "w") as f: f.write("\n".join(map(str, rnd)))
key["A"] = {"signal_file": f"taskA_{n1}.txt", "null_file": f"taskA_{n2}.txt",
            "truth": "signal: x_{n+1}=(37 x_n + 11) mod 101 exactly; null: i.i.d. uniform mod 101"}

# Task B: planted 3-community SBM vs ER with matched density
N = 150; comm = [i % 3 for i in range(N)]; rng.shuffle(comm)
def edges_sbm():
    E = []
    for i in range(N):
        for j in range(i + 1, N):
            p = 0.2 if comm[i] == comm[j] else 0.02
            if rng.random() < p: E.append((i, j))
    return E
E_sbm = edges_sbm(); m = len(E_sbm); dens = m / (N * (N - 1) / 2)
E_er = []
for i in range(N):
    for j in range(i + 1, N):
        if rng.random() < dens: E_er.append((i, j))
g1, g2 = assign("B")
ga = {"signal": E_sbm, "null": E_er}
with open(os.path.join(D, f"taskB_{g1}.edges"), "w") as f: f.write("\n".join(f"{a} {b}" for a, b in E_sbm))
with open(os.path.join(D, f"taskB_{g2}.edges"), "w") as f: f.write("\n".join(f"{a} {b}" for a, b in E_er))
key["B"] = {"signal_file": f"taskB_{g1}.edges", "null_file": f"taskB_{g2}.edges",
            "truth": "signal: 3 planted communities of 50 nodes (p_in=0.2, p_out=0.02); null: Erdos-Renyi with matched density; node labels are shuffled indices"}

# Task C: power law vs independent noise
c1, c2 = assign("C")
xs = [1 + 9 * rng.random() for _ in range(300)]
ys_sig = [2.5 * x ** 1.5 * math.exp(rng.gauss(0, 0.05)) for x in xs]
ys_null = [rng.gauss(10, 3) for _ in xs]
with open(os.path.join(D, f"taskC_{c1}.csv"), "w") as f:
    f.write("x,y\n" + "\n".join(f"{x:.6f},{y:.6f}" for x, y in zip(xs, ys_sig)))
with open(os.path.join(D, f"taskC_{c2}.csv"), "w") as f:
    f.write("x,y\n" + "\n".join(f"{x:.6f},{y:.6f}" for x, y in zip(xs, ys_null)))
key["C"] = {"signal_file": f"taskC_{c1}.csv", "null_file": f"taskC_{c2}.csv",
            "truth": "signal: y = 2.5 * x^1.5 with 5% multiplicative noise; null: y independent of x (mean 10, sd 3)"}

with open(os.path.join(K, "answer_key.json"), "w") as f: json.dump(key, f, indent=2, ensure_ascii=False)
print("data files:", sorted(os.listdir(D)))
