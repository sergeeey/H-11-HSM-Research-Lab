"""Lead-side check of T5-R1 oracle: commitments, recomputed oracle values, residuals.
Runs only on the lead's machine. Parameters are used here only after the run is finished
(or, for the pending r1 query, to compute the answer the lead must send)."""

import hashlib
import math
import random

INST = {
    "r1": ("power", 2.5, 0.8, 5101),
    "r2": ("exp_decay", 60.0, 0.03, 5202),
}
COMMIT = {
    "r1": "e63eeefb12cf0826305c71506ba0063873b97c45d8a80acdf28beb2d51703baa",
    "r2": "c435c746502ebb50c685286428e24d9c24b39764c9d2127c4aece1d52a4ca73f",
}
CANDIDATES = {
    "r1": ["power|2.5|0.8|5101", "power|2.50|0.8|5101"],
    "r2": ["exp_decay|60|0.03|5202", "exp_decay|60.0|0.03|5202", "exp_decay|60|0.030|5202"],
}


def f_true(rep, x):
    fam, a, b, _ = INST[rep]
    return a * x**b if fam == "power" else a * math.exp(-b * x)


def y_oracle(rep, x):
    _, _, _, s = INST[rep]
    g = random.Random(int(round(x * 1000)) + s).gauss(0, 0.02)
    return round(f_true(rep, x) * (1 + g), 6)


print("== SHA-256 commitments ==")
for rep, cands in CANDIDATES.items():
    for s in cands:
        h = hashlib.sha256(s.encode()).hexdigest()
        print(f"{rep} | {s!r} | match={h == COMMIT[rep]}")

OBS = {
    "r1": {
        1: 2.485467,
        100: 103.09758,
        10: 16.641063,
        50: 57.788509,
        20: 26.85281,
        90: 95.096983,
        2: 4.321625,
        15: 20.781383,
        5: 9.05831,
    },
    "r2": {
        1: 58.850271,
        100: 2.963578,
        10: 45.154556,
        20: 33.455724,
        50: 13.477923,
        90: 4.148371,
        95: 3.451447,
        70: 7.288769,
    },
}

print("\n== oracle reproduction and residuals (resid = obs/true - 1; sd of noise = 0.02) ==")
for rep in ("r1", "r2"):
    rs = []
    for x in sorted(OBS[rep]):
        obs = OBS[rep][x]
        rec = y_oracle(rep, x)
        resid = obs / f_true(rep, x) - 1
        z = resid / 0.02
        rs.append(z)
        print(
            f"{rep} x={x:>3} obs={obs:<12} recomputed={rec:<12} match={obs == rec} "
            f"true={f_true(rep, x):.4f} resid={resid * 100:+.2f}% z={z:+.2f}"
        )
    n = len(rs)
    chi2 = sum(z * z for z in rs)
    mean = sum(rs) / n
    print(
        f"{rep}: n={n} mean z={mean:+.2f} sum z^2={chi2:.2f} (expected ~{n}) max|z|={max(abs(z) for z in rs):.2f}"
    )

print("\n== held-out truth (x = 20, 50, 90) ==")
for rep in ("r1", "r2"):
    for x in (20, 50, 90):
        print(f"{rep} x={x}: true={f_true(rep, x):.4f} oracle={y_oracle(rep, x)}")

print("\n== PENDING r1 query (I r1, x=3) ==")
print(f"r1 x=3: y_oracle={y_oracle('r1', 3)} true={f_true('r1', 3):.4f}")
