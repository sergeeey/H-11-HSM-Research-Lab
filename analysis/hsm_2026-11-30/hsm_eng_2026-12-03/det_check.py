"""Reproducibility check: two identical runs must agree on every non-timing field.

Wall-clock compute time (compute_ms_per_step) is excluded by design; it is the only non-deterministic
quantity. Usage: python det_check.py dir_a dir_b
"""
import csv
import json
import sys
from pathlib import Path

a, b = Path(sys.argv[1]), Path(sys.argv[2])
TIMING = {"compute_ms_per_step"}

def load(p):
    with (p / "episodes.csv").open(encoding="utf-8") as fh:
        return [{k: v for k, v in r.items() if k not in TIMING} for r in csv.DictReader(fh)]

ra, rb = load(a), load(b)
assert len(ra) == len(rb), (len(ra), len(rb))
diff = sum(1 for x, y in zip(ra, rb) if x != y)
print(f"episodes: {len(ra)}, rows differing outside timing: {diff}")

def strip(d):
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if k not in TIMING}
    if isinstance(d, list):
        return [strip(x) for x in d]
    return d

sa = strip(json.loads((a / "summary.json").read_text(encoding="utf-8")))
sb = strip(json.loads((b / "summary.json").read_text(encoding="utf-8")))
print("summary identical outside timing:", sa == sb)
