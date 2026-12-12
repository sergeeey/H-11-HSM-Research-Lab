"""Генератор экземпляров для ADV_VALIDATION_2026-12-08 (см. PROTOCOL.md).

Запуск: python make_instances.py 1 2 3 4 5 6 7 8

Пишет в prompts/ только наблюдения (без истинных параметров) и в commitments.txt
SHA-256 от параметров каждого экземпляра. Сами параметры скрипт не выводит и не сохраняет.
"""

# WHY: observations go to prompts/ as plain data; the true parameters are never written,
# so the commitment file only shows the parameters were fixed before any agent ran.

import hashlib
import json
import math
import os
import random
import sys
from typing import Any

FAMILIES: list[str] = ["step", "saturation", "periodic", "quadratic"]
NOISE_SD: float = 0.03
HERE: str = os.path.dirname(os.path.abspath(__file__))


def family(seed: int) -> str:
    return FAMILIES[(seed - 1) % 4]


def params(seed: int) -> dict[str, Any]:
    r = random.Random(1000003 * seed + 17)
    fam = family(seed)
    a = r.uniform(-1.0, 1.0)
    sign = r.choice([-1, 1])
    b = sign * r.uniform(0.8, 1.6)
    p: dict[str, Any] = {"family": fam, "a": a}
    if fam == "step":
        p.update(b=b, t=r.uniform(0.25, 0.75))
    elif fam == "saturation":
        p.update(b=b, k=r.uniform(3.0, 8.0))
    elif fam == "periodic":
        p.update(b=b, period=r.uniform(0.5, 1.0))
    else:
        p.update(c=sign * r.uniform(1.0, 3.0), v=r.uniform(0.3, 0.7))
    return p


def f(p: dict[str, Any], x: float) -> float:
    fam = p["family"]
    if fam == "step":
        return p["a"] + p["b"] * (1.0 if x > p["t"] else 0.0)
    if fam == "saturation":
        return p["a"] + p["b"] * (1.0 - math.exp(-p["k"] * x))
    if fam == "periodic":
        return p["a"] + p["b"] * math.sin(2.0 * math.pi * x / p["period"])
    return p["a"] + p["c"] * (x - p["v"]) ** 2


def observations(seed: int) -> list[tuple[float, float]]:
    p = params(seed)
    r = random.Random(7919 * seed + 5)
    xs = sorted(round(r.uniform(0.0, 1.0), 3) for _ in range(12))
    ys = [round(f(p, x) + r.gauss(0.0, NOISE_SD), 3) for x in xs]
    return list(zip(xs, ys))


def commitment(seed: int) -> str:
    return hashlib.sha256(json.dumps(params(seed), sort_keys=True).encode()).hexdigest()


def main(argv: list[str]) -> None:
    seeds = [int(s) for s in argv]
    out_dir = os.path.join(HERE, "prompts")
    os.makedirs(out_dir, exist_ok=True)
    lines: list[str] = []
    for s in seeds:
        path = os.path.join(out_dir, f"obs_I{s}.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("x\ty\n")
            for x, y in observations(s):
                fh.write(f"{x}\t{y}\n")
        lines.append(f"I{s}\t{commitment(s)}")
    with open(os.path.join(HERE, "commitments.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
